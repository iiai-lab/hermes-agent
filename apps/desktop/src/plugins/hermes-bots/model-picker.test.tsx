/**
 * #95279: the Bot Mode model picker's catalog read must always SETTLE, and it
 * must not churn the network on every surface remount.
 *
 * The read rides the BOT's own socket — a second, lazily dialed pool backend
 * that can wedge (cold pool spawn, dropped remote hop) without the primary
 * socket noticing. Two defects made the picker unusable while Bots was active:
 *
 *   1. The RPC had no deadline, so a wedged dial left it pending forever and
 *      the spinner never settled ("model picker never settles").
 *   2. Every fetch forced `refresh: true`, bypassing the react-query cache, so
 *      each Bots view remount (tab re-front, dialog reopen, pane visibility
 *      flip) knocked the picker back into loading and discarded the staged
 *      selection mid-edit.
 *
 * Pinned here through the real component: bounded settlement into the
 * free-text fallback, one cached unforced read across remounts, and no
 * dispatch at all for a row whose connection is gone.
 */

import type * as HermesSdk from '@hermes/plugin-sdk'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { type ReactNode, useState } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { translateBots } from './i18n-test-helper'
import { defaultProfileDonor, ModelPicker } from './model-picker'
import type { ProfileRoute, RosterRow } from './types'

const { hostMock } = vi.hoisted(() => ({
  hostMock: {
    request: vi.fn(),
    requestProfile: vi.fn(),
    state: {
      connectionId: { get: () => 'local' },
      gateway: { get: () => 'open' },
      profile: { get: (): string => 'default' }
    }
  }
}))

vi.mock('@hermes/plugin-sdk', async () => {
  const { useQuery } = await import('@tanstack/react-query')
  const { createContext, useContext } = await import('react')
  const PickContext = createContext<(value: string) => void>(() => undefined)
  const { catalogProviderMatches, useI18n } = await vi.importActual<typeof HermesSdk>('@hermes/plugin-sdk')

  return {
    Button: (props: React.ComponentProps<'button'>) => <button {...props} />,
    catalogProviderMatches,
    GlyphSpinner: () => <span data-testid="spinner" />,
    host: hostMock,
    Input: (props: React.ComponentProps<'input'>) => <input {...props} />,
    Select: ({ children, onValueChange }: { children: ReactNode; onValueChange?: (value: string) => void }) => (
      <PickContext.Provider value={onValueChange ?? (() => undefined)}>
        <div>{children}</div>
      </PickContext.Provider>
    ),
    SelectContent: ({ children }: { children: ReactNode }) => <div>{children}</div>,
    SelectItem: function SelectItem({ children, value }: { children: ReactNode; value: string }) {
      const pick = useContext(PickContext)

      return (
        <div data-select-value={value} onClick={() => pick(value)}>
          {children}
        </div>
      )
    },
    SelectTrigger: ({ children }: { children: ReactNode }) => <div>{children}</div>,
    SelectValue: () => null,
    useI18n,
    usePluginI18n: () => translateBots,
    useQuery
  }
})

vi.mock('./shared', () => ({ ID: 'hermes-bots' }))

const remoteBot = {
  connectionId: 'remote-a',
  name: 'default',
  remoteSource: true,
  route: { connectionId: 'remote-a', mode: 'remote', profile: 'default', targetProfile: 'backend-default' },
  sourceScoped: true,
  targetProfile: 'backend-default'
} as RosterRow

/** One client per render group, so "did the remount refetch?" is a real
 *  question about the cache rather than about a fresh store. */
let client: QueryClient

function mount(bot: null | RosterRow) {
  const wrapper = ({ children }: { children: ReactNode }) => (
    <QueryClientProvider client={client}>{children}</QueryClientProvider>
  )

  return render(<ModelPicker bot={bot} onChange={vi.fn()} value={{ model: '', provider: '' }} />, { wrapper })
}

/** Mount with the selection a saved bot profile would carry into the editor. */
function mountWithSelection(bot: null | RosterRow, value: { model: string; provider: string }) {
  const wrapper = ({ children }: { children: ReactNode }) => (
    <QueryClientProvider client={client}>{children}</QueryClientProvider>
  )

  return render(<ModelPicker bot={bot} onChange={vi.fn()} value={value} />, { wrapper })
}

/** The fallback the picker paints when the catalog is unavailable. */
const isFreeText = (container: HTMLElement) =>
  Boolean(container.querySelector('input[placeholder*="omnirouter"]')) &&
  !container.querySelector('[data-testid="spinner"]')

beforeEach(() => {
  vi.clearAllMocks()
  client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
})

afterEach(() => {
  vi.useRealTimers()
})

describe('a bot gateway that never answers', () => {
  it('settles into the free-text fallback instead of spinning forever', async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true })
    hostMock.requestProfile.mockReturnValue(new Promise(() => undefined))

    const { container } = mount(remoteBot)

    expect(container.querySelector('[data-testid="spinner"]')).toBeTruthy()

    await vi.advanceTimersByTimeAsync(30_000)
    await waitFor(() => expect(isFreeText(container)).toBe(true))
  })
})

describe('the catalog read', () => {
  it('rides the bot’s own route, unforced, and survives a remount from cache', async () => {
    hostMock.requestProfile.mockResolvedValue({ providers: [{ models: ['m1'], name: 'Prov', slug: 'prov' }] })

    const first = mount(remoteBot)

    await waitFor(() => expect(hostMock.requestProfile).toHaveBeenCalledTimes(1))

    expect(hostMock.requestProfile).toHaveBeenCalledWith(remoteBot.route, 'model.options', {
      explicit_only: false,
      include_unconfigured: true
    })
    // A forced refresh here is what re-entered the loading state on every
    // remount and wiped the user's in-progress pick.
    expect(hostMock.requestProfile.mock.calls[0][2]).not.toHaveProperty('refresh')

    first.unmount()

    const second = mount(remoteBot)

    await waitFor(() => expect(second.container.querySelector('[data-testid="spinner"]')).toBeNull())
    expect(hostMock.requestProfile).toHaveBeenCalledTimes(1)
  })

  it('never dispatches for a row whose connection was removed', async () => {
    const orphan = { name: 'ghost', remoteSource: true } as RosterRow
    const { container } = mount(orphan)

    await waitFor(() => expect(isFreeText(container)).toBe(true))
    expect(hostMock.request).not.toHaveBeenCalled()
    expect(hostMock.requestProfile).not.toHaveBeenCalled()
  })

  it('reads the ambient gateway for a local bot', async () => {
    hostMock.request.mockResolvedValue({ providers: [] })

    mount({ name: 'default' } as RosterRow)

    await waitFor(() => expect(hostMock.request).toHaveBeenCalledTimes(1))
    expect(hostMock.request).toHaveBeenCalledWith('model.options', {
      explicit_only: false,
      include_unconfigured: true
    })
  })

  it('shares one cache entry between two bots on the same route', async () => {
    hostMock.requestProfile.mockResolvedValue({ providers: [{ models: ['m1'], slug: 'prov' }] })

    mount(remoteBot)
    await waitFor(() => expect(hostMock.requestProfile).toHaveBeenCalledTimes(1))

    mount({ ...remoteBot, name: 'default' } as RosterRow)
    await waitFor(() => expect(hostMock.requestProfile).toHaveBeenCalledTimes(1))
  })
})

describe('the manual-entry form vs the dropdowns (#121875)', () => {
  it('shows the dropdowns on the FIRST open once the async catalog resolves', async () => {
    // The saved provider is known to the catalog, but the read is still in
    // flight at mount — exactly the first-open state of the Edit flow. The
    // picker must not latch the manual-entry form from the empty inventory
    // it paints before the data arrives.
    let resolveCatalog!: (value: { providers: Array<{ models: string[]; name?: string; slug: string }> }) => void
    hostMock.requestProfile.mockReturnValue(
      new Promise(resolve => {
        resolveCatalog = resolve
      })
    )

    const { container } = mountWithSelection(remoteBot, { model: 'm1', provider: 'prov' })

    // Still loading: spinner, no form yet.
    expect(container.querySelector('[data-testid="spinner"]')).toBeTruthy()

    resolveCatalog({ providers: [{ models: ['m1'], name: 'Prov', slug: 'prov' }] })

    await waitFor(() => expect(container.querySelector('[data-testid="spinner"]')).toBeNull())
    expect(isFreeText(container)).toBe(false)
  })

  it('keeps the manual form for a provider the catalog does not know, and Back to dropdowns still returns', async () => {
    hostMock.requestProfile.mockResolvedValue({ providers: [{ models: ['m1'], slug: 'prov' }] })

    const { container } = mountWithSelection(remoteBot, { model: 'custom-model', provider: 'my-router' })

    // Unknown even to the LOADED inventory: the manual form is the only way
    // to keep editing the hand-typed provider/model pair.
    await waitFor(() => expect(isFreeText(container)).toBe(true))

    // The explicit "Back to dropdowns" gesture still wins over the derived
    // form — it is the user's choice, not the catalog's.
    fireEvent.click(screen.getByRole('button'))
    await waitFor(() => expect(isFreeText(container)).toBe(false))
  })
})

describe('provider option labels', () => {
  /** The real SelectItem mirrors its children into the trigger, so what the
   *  list shows is what the closed field shows. The stub exposes each item's
   *  stored `value` as a data attribute so the label and value are read together. */
  async function providerRows(providers: Array<{ models?: string[]; name?: string; slug: string }>) {
    hostMock.requestProfile.mockResolvedValue({ providers })

    const { container } = mountWithSelection(remoteBot, { model: '', provider: '' })

    await waitFor(() => expect(container.querySelector('[data-testid="spinner"]')).toBeNull())

    return Array.from(container.querySelectorAll('[data-select-value]')).map(row => ({
      label: row.textContent,
      value: row.getAttribute('data-select-value')
    }))
  }

  const providerOnly = (rows: Array<{ label: null | string; value: null | string }>) =>
    rows.filter(r => !r.value?.startsWith('__'))

  it('shows the name alone, without the slug in parentheses', async () => {
    const rows = await providerRows([
      { name: 'Claude SDK', slug: 'claude-subscription-directsdk-experimental' },
      { name: 'Nous', slug: 'nous' }
    ])

    // The special rows ("Inherit (launch profile)") carry their own wording.
    expect(providerOnly(rows).map(r => r.label)).toEqual(['Claude SDK', 'Nous'])
  })

  it('keeps the slug as the stored value', async () => {
    const rows = await providerRows([{ name: 'Claude SDK', slug: 'claude-subscription-directsdk-experimental' }])

    expect(rows).toContainEqual({ label: 'Claude SDK', value: 'claude-subscription-directsdk-experimental' })
  })

  it('falls back to the slug when the provider has no name', async () => {
    const rows = await providerRows([{ slug: 'bare-slug' }])

    expect(rows).toContainEqual({ label: 'bare-slug', value: 'bare-slug' })
  })

  it('appends the slug only to rows whose name another provider shares', async () => {
    const rows = await providerRows([
      { name: 'Same', slug: 'same-a' },
      { name: 'Same', slug: 'same-b' },
      { name: 'Unique', slug: 'unique' }
    ])

    expect(rows).toContainEqual({ label: 'Same (same-a)', value: 'same-a' })
    expect(rows).toContainEqual({ label: 'Same (same-b)', value: 'same-b' })
    expect(rows).toContainEqual({ label: 'Unique', value: 'unique' })
  })

  it('keeps the unsigned-in suffix after the bare name', async () => {
    const rows = await providerRows([{ authenticated: false, name: 'Cursor SDK', slug: 'cursor' } as never])

    expect(providerOnly(rows)[0]?.label).toMatch(/^Cursor SDK — /)
    expect(providerOnly(rows)[0]?.label).not.toContain('(cursor)')
  })

  it('leaves the special rows alone', async () => {
    const rows = await providerRows([{ name: 'Prov', slug: 'prov' }])

    expect(rows.filter(r => r.value?.startsWith('__')).map(r => r.value)).toEqual(['__default__', '__custom__'])
  })
})

describe('a saved custom provider', () => {
  it('matches its catalog row through the custom:<key> alias', async () => {
    // model.options reports a user-defined provider as `custom:<key>`, while
    // the catalog row carries the bare key as its slug plus the alias list.
    hostMock.requestProfile.mockResolvedValue({
      providers: [{ aliases: ['custom:lab', 'lab'], models: ['lab-small', 'lab-large'], name: 'Lab', slug: 'lab' }]
    })

    const { container } = mountWithSelection(remoteBot, { model: 'lab-large', provider: 'custom:lab' })

    await waitFor(() => expect(container.querySelector('[data-testid="spinner"]')).toBeNull())
    expect(isFreeText(container)).toBe(false)
    expect(screen.getByText('lab-small')).toBeTruthy()
  })
})

/**
 * A non-default bot's gateway reports a plugin provider (Cursor SDK, Claude
 * SDK) without a real catalog — an unconfigured skeleton (`models: []`) or, once
 * the profile pins it, only the saved model — because plugin discovery and
 * logins are per profile home. The DEFAULT profile of the same connection lists
 * the provider with its real catalog. The profile editor must still offer those
 * models as a dropdown, say plainly that the bot is not signed in, and never
 * leave the model field showing something other than what a save would send.
 */
const localRoute = (profile: string) => ({ connectionId: 'local', mode: 'local', profile, targetProfile: profile })

const localBot = (name: string) =>
  ({
    connectionId: 'local',
    connectionKind: 'local',
    name,
    route: localRoute(name),
    sourceScoped: true,
    targetProfile: name
  }) as RosterRow

const manga = localBot('manga-name-director')
// The real default bot ("haru") also carries a route, pointing at itself.
const haru = localBot('default')

const skeleton = (slug: string, name: string, extra: Record<string, unknown> = {}) => ({
  authenticated: false,
  models: [],
  name,
  slug,
  source: 'canonical',
  ...extra
})

const catalog = (slug: string, name: string, models: string[]) => ({ authenticated: true, models, name, slug })

/** Answers each profile route from its own inventory. */
function serve(inventories: { default?: unknown; own?: unknown }) {
  hostMock.requestProfile.mockImplementation(async (route: { profile: string }) =>
    route.profile === 'default' ? inventories.default : inventories.own
  )
}

const routesAsked = () => hostMock.requestProfile.mock.calls.map(([route]) => (route as { profile: string }).profile)

const inputs = (container: HTMLElement) => [...container.querySelectorAll('input')]

/** Controlled host for the picker: what the dialog keeps in state, plus a dump of it. */
function Harness({ bot, initial }: { bot: null | RosterRow; initial: { model: string; provider: string } }) {
  const [value, setValue] = useState(initial)

  return (
    <>
      <ModelPicker bot={bot} onChange={patch => setValue(prev => ({ ...prev, ...patch }))} value={value} />
      <output data-testid="state">{JSON.stringify(value)}</output>
    </>
  )
}

const stateOf = () => JSON.parse(screen.getByTestId('state').textContent || '{}') as { model: string; provider: string }

function mountHarness(bot: null | RosterRow, initial = { model: '', provider: '' }) {
  const wrapper = ({ children }: { children: ReactNode }) => (
    <QueryClientProvider client={client}>{children}</QueryClientProvider>
  )

  return render(<Harness bot={bot} initial={initial} />, { wrapper })
}

describe('a provider the bot’s own gateway lists without a catalog', () => {
  it.each([
    ['cursor', 'Cursor SDK', ['auto', 'composer-2.5']],
    [
      'claude-subscription-directsdk-experimental',
      'Claude Subscription DirectSDK (Experimental)',
      ['claude-sonnet-5-5[1m]', 'claude-haiku-5-5[1m]']
    ]
  ])('offers the default profile’s %s catalog as a dropdown', async (slug, name, models) => {
    serve({ default: { providers: [catalog(slug, name, models)] }, own: { providers: [skeleton(slug, name)] } })

    const { container } = mountWithSelection(manga, { model: '', provider: slug })

    await waitFor(() => expect(screen.getByText(models[0])).toBeTruthy())
    expect(screen.getByText(models[1])).toBeTruthy()
    // The model field is the dropdown, so the free-text model box is gone.
    expect(inputs(container)).toHaveLength(0)
    // Borrowed from the default PROFILE of the bot's own connection, never the window's ambient gateway.
    expect(routesAsked().sort()).toEqual(['default', 'manga-name-director'])
    expect(hostMock.requestProfile).toHaveBeenCalledWith(localRoute('default'), 'model.options', {
      explicit_only: false,
      include_unconfigured: true
    })
    expect(hostMock.request).not.toHaveBeenCalled()
  })

  it('keeps the bot’s own catalog where it has one, even while another row is borrowed', async () => {
    serve({
      default: { providers: [catalog('prov', 'Prov', ['default-model']), catalog('cursor', 'Cursor SDK', ['auto'])] },
      own: { providers: [catalog('prov', 'Prov', ['bot-model']), skeleton('cursor', 'Cursor SDK')] }
    })

    mountWithSelection(manga, { model: 'bot-model', provider: 'prov' })

    await waitFor(() => expect(screen.getByText('bot-model')).toBeTruthy())
    // The borrowed read really fired (a skeleton row exists) …
    await waitFor(() => expect(routesAsked()).toContain('default'))
    // … and still did not overwrite the row that had its own list.
    expect(screen.queryByText('default-model')).toBeNull()
  })

  it('does not ask anyone when every row already has its own catalog', async () => {
    serve({ default: { providers: [] }, own: { providers: [catalog('prov', 'Prov', ['bot-model'])] } })

    mountWithSelection(manga, { model: 'bot-model', provider: 'prov' })

    await waitFor(() => expect(screen.getByText('bot-model')).toBeTruthy())
    await new Promise(resolve => setTimeout(resolve, 50))
    expect(routesAsked()).toEqual(['manga-name-director'])
  })

  it('completes a pinned-but-unauthenticated provider (configured-current) with the default catalog', async () => {
    serve({
      default: { providers: [catalog('cursor', 'Cursor SDK', ['auto', 'composer-2.5'])] },
      own: {
        providers: [skeleton('cursor', 'Cursor SDK', { models: ['old-pinned-model'], source: 'configured-current' })]
      }
    })

    mountWithSelection(manga, { model: 'old-pinned-model', provider: 'cursor' })

    await waitFor(() => expect(screen.getByText('composer-2.5')).toBeTruthy())
    // The saved model stays selectable (the Select would render blank without it) and is not duplicated.
    expect(screen.getAllByText('old-pinned-model')).toHaveLength(1)
    expect(screen.getByText('auto')).toBeTruthy()
  })

  it('keeps a saved model the catalog does not list visible', async () => {
    serve({ own: { providers: [catalog('prov', 'Prov', ['m1'])] } })

    mountWithSelection(manga, { model: 'hand-typed-id', provider: 'prov' })

    await waitFor(() => expect(screen.getByText('hand-typed-id')).toBeTruthy())
    expect(screen.getByText('m1')).toBeTruthy()
  })

  it('falls back to the free-text model box when the default profile cannot answer either', async () => {
    hostMock.requestProfile.mockImplementation(async (route: { profile: string }) => {
      if (route.profile === 'default') {
        throw new Error('gateway down')
      }

      return { providers: [skeleton('cursor', 'Cursor SDK')] }
    })

    const { container } = mountWithSelection(manga, { model: '', provider: 'cursor' })

    await waitFor(() => expect(routesAsked()).toContain('default'))
    await waitFor(() => expect(inputs(container)).toHaveLength(1))
    expect(inputs(container)[0].disabled).toBe(false)
  })

  it('settles out of "loading models" after the 20s budget when the default profile never answers', async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true })
    hostMock.requestProfile.mockImplementation((route: { profile: string }) =>
      route.profile === 'default'
        ? new Promise(() => undefined)
        : Promise.resolve({ providers: [skeleton('cursor', 'Cursor SDK')] })
    )

    const { container } = mountWithSelection(manga, { model: '', provider: 'cursor' })

    await waitFor(() => expect(inputs(container)[0]?.placeholder).toBe('Loading models…'))
    expect(inputs(container)[0].disabled).toBe(true)

    await vi.advanceTimersByTimeAsync(30_000)
    await waitFor(() => expect(inputs(container)[0]?.placeholder).not.toBe('Loading models…'))
    expect(inputs(container)[0].disabled).toBe(false)
  })
})

describe('who a bot may borrow a catalog from', () => {
  it('never mixes this machine’s catalog into a remote bot', async () => {
    hostMock.requestProfile.mockResolvedValue({ providers: [skeleton('cursor', 'Cursor SDK')] })
    hostMock.request.mockResolvedValue({ providers: [catalog('cursor', 'Cursor SDK', ['auto'])] })

    const { container } = mountWithSelection(remoteBot, { model: '', provider: 'cursor' })

    await waitFor(() => expect(inputs(container)).toHaveLength(1))
    await new Promise(resolve => setTimeout(resolve, 50))
    expect(hostMock.requestProfile).toHaveBeenCalledTimes(1)
    expect(hostMock.request).not.toHaveBeenCalled()
    expect(screen.queryByText('auto')).toBeNull()
  })

  it('reads the default profile even when the window’s active profile is another one', async () => {
    hostMock.state.profile = { get: () => 'someone-else' }
    serve({
      default: { providers: [catalog('cursor', 'Cursor SDK', ['auto'])] },
      own: { providers: [skeleton('cursor', 'Cursor SDK')] }
    })

    mountWithSelection(manga, { model: '', provider: 'cursor' })

    await waitFor(() => expect(screen.getByText('auto')).toBeTruthy())
    expect(routesAsked()).toContain('default')
    expect(hostMock.request).not.toHaveBeenCalled()
    hostMock.state.profile = { get: () => 'default' }
  })

  it('does not read the default profile twice for the default bot itself', async () => {
    // The default bot's own inventory is the default profile's: serve it there.
    serve({ default: { providers: [skeleton('cursor', 'Cursor SDK')] } })

    mountWithSelection(haru, { model: '', provider: 'cursor' })

    // The bot's own read really rendered (its unauthenticated note shows) …
    await waitFor(() => expect(screen.getByText(/not signed in to this provider/)).toBeTruthy())
    await new Promise(resolve => setTimeout(resolve, 50))
    // … and exactly one read happened, none of it borrowed from itself or the ambient gateway.
    expect(routesAsked()).toEqual(['default'])
    expect(hostMock.request).not.toHaveBeenCalled()
  })

  it('names a donor only for a non-default bot on a local connection', () => {
    expect(defaultProfileDonor(null)).toBeNull()
    expect(defaultProfileDonor(localRoute('default') as ProfileRoute)).toBeNull()
    expect(defaultProfileDonor(remoteBot.route as ProfileRoute)).toBeNull()
    expect(defaultProfileDonor(localRoute('manga-name-director') as ProfileRoute)?.route).toEqual(localRoute('default'))
  })

  it('does not double-read the ambient gateway for a bot that already rides it', async () => {
    hostMock.request.mockResolvedValue({ providers: [skeleton('cursor', 'Cursor SDK')] })

    mountWithSelection({ name: 'default' } as RosterRow, { model: '', provider: 'cursor' })

    await waitFor(() => expect(hostMock.request).toHaveBeenCalledTimes(1))
    await new Promise(resolve => setTimeout(resolve, 50))
    expect(hostMock.request).toHaveBeenCalledTimes(1)
    expect(hostMock.requestProfile).not.toHaveBeenCalled()
  })
})

describe('switching provider keeps the model field and the saved state in step', () => {
  const inventories = {
    default: { providers: [catalog('cursor', 'Cursor SDK', ['auto', 'composer-2.5'])] },
    own: { providers: [skeleton('cursor', 'Cursor SDK')] }
  }

  it('selects the first borrowed model in state, not just on screen', async () => {
    serve(inventories)
    mountHarness(manga)

    await waitFor(() => expect(routesAsked()).toContain('default'))
    fireEvent.click(await screen.findByText(/^Cursor SDK/))

    await waitFor(() => expect(stateOf()).toEqual({ model: 'auto', provider: 'cursor' }))
  })

  it('shows "loading" while the borrowed catalog is in flight, then puts the first model into state', async () => {
    let resolveDefault!: (value: unknown) => void
    hostMock.requestProfile.mockImplementation((route: { profile: string }) =>
      route.profile === 'default'
        ? new Promise(resolve => {
            resolveDefault = resolve
          })
        : Promise.resolve(inventories.own)
    )

    const { container } = mountHarness(manga)

    fireEvent.click(await screen.findByText(/^Cursor SDK/))

    // Nothing to pick yet: the field says so instead of pretending, and state is still empty.
    await waitFor(() => expect(inputs(container)[0]?.placeholder).toBe('Loading models…'))
    expect(stateOf()).toEqual({ model: '', provider: 'cursor' })

    resolveDefault(inventories.default)

    await waitFor(() => expect(stateOf()).toEqual({ model: 'auto', provider: 'cursor' }))
    expect(screen.getByText('composer-2.5')).toBeTruthy()
  })
})

describe('a pending first model never lands in a field the user took over', () => {
  const pendingSetup = () => {
    let resolveDefault!: (value: unknown) => void
    hostMock.requestProfile.mockImplementation((route: { profile: string }) =>
      route.profile === 'default'
        ? new Promise(resolve => {
            resolveDefault = resolve
          })
        : Promise.resolve({ providers: [skeleton('cursor', 'Cursor SDK')] })
    )

    return (inventory: unknown) => resolveDefault(inventory)
  }

  const borrowed = { providers: [catalog('cursor', 'Cursor SDK', ['auto', 'composer-2.5'])] }

  it('stays out of the manual-entry field', async () => {
    const resolveDefault = pendingSetup()
    mountHarness(manga)

    fireEvent.click(await screen.findByText(/^Cursor SDK/))
    fireEvent.click(screen.getByText(/Enter manually/))

    resolveDefault(borrowed)
    await new Promise(resolve => setTimeout(resolve, 50))

    expect(stateOf()).toEqual({ model: '', provider: 'cursor' })
  })

  it('stays out of an inherited (cleared) selection', async () => {
    const resolveDefault = pendingSetup()
    mountHarness(manga)

    fireEvent.click(await screen.findByText(/^Cursor SDK/))
    fireEvent.click(screen.getByText('Inherit (launch profile)'))

    resolveDefault(borrowed)
    await new Promise(resolve => setTimeout(resolve, 50))

    expect(stateOf()).toEqual({ model: '', provider: '' })
  })
})

describe('telling the user the bot is not signed in', () => {
  it('marks unauthenticated providers and explains a borrowed list, passing on the gateway’s warning', async () => {
    serve({
      default: { providers: [catalog('cursor', 'Cursor SDK', ['auto'])] },
      own: { providers: [skeleton('cursor', 'Cursor SDK', { warning: 'Set CURSOR_API_KEY to sign in.' })] }
    })

    mountWithSelection(manga, { model: 'auto', provider: 'cursor' })

    await waitFor(() => expect(screen.getByText(/borrowed from the default profile/)).toBeTruthy())
    expect(screen.getByText(/Set CURSOR_API_KEY to sign in\./)).toBeTruthy()
    expect(screen.getByText(/^Cursor SDK — not signed in on this bot/)).toBeTruthy()
  })

  it('stays quiet for a provider the bot is signed in to', async () => {
    serve({ own: { providers: [catalog('prov', 'Prov', ['m1'])] } })

    mountWithSelection(manga, { model: 'm1', provider: 'prov' })

    await waitFor(() => expect(screen.getByText('m1')).toBeTruthy())
    expect(screen.queryByText(/not signed in/)).toBeNull()
  })
})
