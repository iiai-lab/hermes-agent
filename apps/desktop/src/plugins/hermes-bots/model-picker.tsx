/**
 * Provider + model dropdowns backed by the gateway's `model.options`
 * inventory, plus the bounded fetch that keeps a wedged bot socket from
 * spinning the picker forever.
 *
 * Shared by the advanced profile editor and the create dialog.
 */

import {
  Button,
  catalogProviderMatches,
  GlyphSpinner,
  Input,
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
  useI18n,
  useQuery
} from '@hermes/plugin-sdk'
import { useEffect, useState } from 'react'

import { labeled } from './dialog-parts'
import { useBots } from './i18n'
import { botRouteKey, requestForBot, resolveBotConnectionRoute } from './routing'
import { ID } from './shared'
import type { ProfileRoute, RosterRow } from './types'

// ── model picker (provider/model dropdowns via model.options) ───────────────

// #95279: the picker's catalog read rides the BOT's own socket — a lazily
// dialed second backend that can wedge (cold pool spawn, dropped remote hop)
// without the primary socket ever noticing. An unbounded RPC there left the
// query pending forever and the picker spinning ("never settles"). Bound every
// attempt: past the budget the query rejects and ModelPicker falls back to its
// free-text inputs instead of an eternal GlyphSpinner.
const MODEL_OPTIONS_SETTLE_MS = 20000
const DEFAULT_PROFILE = 'default'

function boundedModelOptionsFetch<T>(fetch: Promise<T>, settleMs = MODEL_OPTIONS_SETTLE_MS): Promise<T> {
  // window.setTimeout (not bare setTimeout): bare vm test harnesses expose
  // timers only through the window shim. With no scheduler at all, degrade to
  // the old unbounded behavior rather than not fetching.
  const scope = typeof window === 'undefined' ? null : window

  if (!scope || typeof scope.setTimeout !== 'function') {
    return fetch
  }

  // `any`: the timer id is assigned synchronously by the executor below, but
  // it is still `null` on the declaration TypeScript sees from the closure,
  // and clearTimeout's signature takes `number | undefined`.
  let timerId: any = null

  const deadline = new Promise<never>((_, reject) => {
    timerId = scope.setTimeout(() => {
      reject(new Error(`model.options did not answer within ${Math.round(settleMs / 1000)}s (#95279 settle guard)`))
    }, settleMs)
  })

  return Promise.race([fetch, deadline]).finally(() => scope.clearTimeout(timerId))
}

/** One provider row of the gateway's `model.options` inventory. Entries in
 *  `models` are bare slugs on current gateways and objects on older ones. */
interface ModelProviderOption {
  aliases?: null | string[]
  /** False when the answering profile holds no credentials for the provider. */
  authenticated?: boolean
  /** Client-side mark: `models` was filled from the default profile's catalog. */
  borrowed?: boolean
  models?: Array<string | { id?: string; name?: string }>
  name?: string
  slug: string
  /** `configured-current` = the profile pins this provider but is not signed in to it. */
  source?: string
  warning?: string
}
interface ModelOptionsResult {
  providers?: ModelProviderOption[]
}

/** The name alone is what the user reads; the slug in parentheses is only
 *  added when another provider shares that name, so the two rows stay
 *  distinguishable. No name falls back to the slug. The stored value is always
 *  the slug (set on the SelectItem), never this label. */
function providerLabel(provider: ModelProviderOption, providers: ModelProviderOption[]): string {
  if (!provider.name) {
    return provider.slug
  }

  const shared = providers.some(other => other !== provider && other.name === provider.name)

  return shared ? `${provider.name} (${provider.slug})` : provider.name
}

const MODEL_OPTIONS_PARAMS = { include_unconfigured: true, explicit_only: false }

function modelIds(provider: ModelProviderOption | null | undefined): string[] {
  return (provider?.models || []).map(m => (typeof m === 'string' ? m : m.id || m.name || '')).filter(Boolean)
}

/** An unauthenticated row never carries a real catalog: either an empty
 *  skeleton, or the single model the profile has pinned (`configured-current`). */
function lacksCatalog(provider: ModelProviderOption): boolean {
  return !modelIds(provider).length || (provider.authenticated === false && provider.source === 'configured-current')
}

/**
 * A bot whose profile has no credentials for a plugin provider (Cursor SDK,
 * Claude SDK, ...) gets that provider back from its own gateway without a real
 * catalog: plugin discovery and logins are per profile home. The catalog itself
 * is not per profile, so fill those rows from the default profile's row for the
 * same provider. The bot's own ids stay first (a pinned model must remain
 * selectable); a row that already has a catalog is never touched.
 */
export function withFallbackModels(
  providers: ModelProviderOption[],
  fallback: ModelProviderOption[] | undefined
): ModelProviderOption[] {
  if (!fallback?.length) {
    return providers
  }

  return providers.map(p => {
    if (!lacksCatalog(p)) {
      return p
    }

    const donated = modelIds(fallback.find(f => catalogProviderMatches(f, p.slug)))

    return donated.length ? { ...p, borrowed: true, models: [...new Set([...modelIds(p), ...donated])] } : p
  })
}

/** The default profile on the bot's own (local) connection — the only place a
 *  bot may borrow a catalog from. A remote connection has its own plugins and
 *  models, and the default bot has nothing to borrow from itself. */
export function defaultProfileDonor(route: null | ProfileRoute): null | Partial<RosterRow> {
  if (!route || route.mode !== 'local' || route.targetProfile === DEFAULT_PROFILE) {
    return null
  }

  return {
    name: DEFAULT_PROFILE,
    route: Object.freeze({
      connectionId: route.connectionId,
      mode: 'local',
      profile: DEFAULT_PROFILE,
      targetProfile: DEFAULT_PROFILE
    }),
    sourceScoped: true
  }
}

function useModelOptions(bot: null | RosterRow = null) {
  // Hook body runs during render: an orphaned row must paint the picker
  // disabled/erroring, not throw into the pane's error boundary.
  const resolved = bot ? resolveBotConnectionRoute(bot) : null
  const route = resolved?.status === 'resolved' ? resolved.route : null
  const orphaned = resolved?.status === 'owner_removed'

  const own = useQuery<ModelOptionsResult>({
    queryKey: [ID, 'model-options', route ? botRouteKey(route) : 'active'],
    // No forced `refresh`: forcing a network read on EVERY mount bypassed the
    // staleTime cache, so each Bots view remount (tab re-front, dialog reopen,
    // pane visibility flip) knocked the picker back into its loading state and
    // discarded the user's staged selection mid-edit (#95279). The cached read
    // still refreshes per staleTime like every other surface's catalog.
    queryFn: () =>
      boundedModelOptionsFetch(
        requestForBot(bot, 'model.options', MODEL_OPTIONS_PARAMS) as Promise<ModelOptionsResult>
      ),
    enabled: !orphaned,
    staleTime: 120000,
    retry: false
  })

  const donor = defaultProfileDonor(route)
  const needsFallback = Boolean(donor) && (own.data?.providers || []).some(p => p?.slug && lacksCatalog(p))

  // The donor's key is the default bot's own picker key, so the two share one cache entry.
  const donorRoute = resolveBotConnectionRoute(donor).route

  const fallback = useQuery<ModelOptionsResult>({
    queryKey: [ID, 'model-options', donorRoute ? botRouteKey(donorRoute) : 'no-donor'],
    queryFn: () =>
      boundedModelOptionsFetch(
        requestForBot(donor, 'model.options', MODEL_OPTIONS_PARAMS) as Promise<ModelOptionsResult>
      ),
    enabled: needsFallback,
    staleTime: 120000,
    retry: false
  })

  const providers = own.data?.providers
  const data = providers
    ? { ...own.data, providers: withFallbackModels(providers, fallback.data?.providers) }
    : own.data

  return { data, error: own.error, fallbackPending: needsFallback && fallback.isLoading, isLoading: own.isLoading }
}

/** One line under the pickers for a provider this bot is not signed in to: says
 *  the list is the default profile's (when it is) and passes on the gateway's
 *  own hint (`warning`, e.g. which key or login is missing) when it sent one. */
function providerNote(
  editor: { borrowedCatalogNote: string; providerUnauthenticatedNote: string },
  provider: ModelProviderOption
): string {
  const lead = provider.borrowed ? editor.borrowedCatalogNote : editor.providerUnauthenticatedNote

  return [lead, provider.warning].filter(Boolean).join(' ')
}

/**
 * Provider + model dropdowns from the gateway's configured inventory — the
 * same data the core model picker shows. `value = {provider, model}`;
 * onChange receives the merged patch.
 */
/** The two fields a profile pins for its model. */
interface ModelSelection {
  model: string
  provider: string
}
/** ModelPicker only ever emits the field(s) it just changed, so consumers can
 *  test membership with `in` and leave the rest of their state untouched. */
type ModelSelectionPatch = { model: string } | { model: string; provider: string } | { provider: string }
interface ModelPickerProps {
  bot?: null | RosterRow
  onChange: (patch: ModelSelectionPatch) => void
  placeholderModel?: string
  value: ModelSelection
}

export function ModelPicker({ bot = null, value, onChange, placeholderModel }: ModelPickerProps) {
  const b = useBots()
  const { t } = useI18n()
  const { data, isLoading, error, fallbackPending } = useModelOptions(bot)

  // Hooks are ALWAYS declared up front, before any conditional return.
  // Declaring them after a return trips React error #310.
  const NONE = '__default__'
  const CUSTOM = '__custom__'
  const providers = (data?.providers || []).filter(p => p && p.slug)

  const isKnown =
    !value.provider || value.provider === NONE || providers.some(p => catalogProviderMatches(p, value.provider))

  // The manual-entry latch is the USER's choice only. Seeding it from
  // `isKnown` froze whatever the catalog state was at first paint: on the
  // first open the async read had not resolved yet, so a configured provider
  // read as unknown and the picker latched into free text — the dropdown
  // only appeared on the second open, from the cached catalog. `null` means
  // "no user choice yet": derive from the LIVE catalog, so a provider the
  // loaded inventory knows flips to the dropdowns when data arrives, while
  // one it does not know still gets the free-text form.
  const [manualEntry, setManualEntry] = useState<boolean | null>(null)
  const useFreeText = manualEntry ?? !isKnown

  const activeProvider = providers.find(p => catalogProviderMatches(p, value.provider)) || null
  const models = modelIds(activeProvider)

  // A provider switched to while its borrowed catalog is still in flight has
  // no first model to pick yet. The field shows "loading" meanwhile; once the
  // catalog lands, state takes the first model — what the dropdown shows is
  // what a save sends.
  const [pendingFirstModel, setPendingFirstModel] = useState<null | string>(null)

  useEffect(() => {
    if (pendingFirstModel === null || pendingFirstModel !== value.provider || fallbackPending) {
      return
    }

    setPendingFirstModel(null)

    if (!value.model && models[0]) {
      onChange({ model: models[0] })
    }
  }, [fallbackPending, models, onChange, pendingFirstModel, value.model, value.provider])

  if (isLoading) {
    return (
      <div className="flex justify-center py-2">
        <GlyphSpinner className="text-(--ui-text-tertiary)" spinner="breathe" />
      </div>
    )
  }

  if (error || !providers.length) {
    // Fallback: free text (older gateway or empty inventory).
    return (
      <div className="grid grid-cols-2 gap-2.5">
        {labeled(
          t.settings.model.provider,
          <Input
            onChange={event =>
              onChange({
                provider: event.target.value
              })
            }
            placeholder="omnirouter / 9router / nous …"
            value={value.provider}
          />
        )}
        {labeled(
          t.settings.model.model,
          <Input
            onChange={event =>
              onChange({
                model: event.target.value
              })
            }
            placeholder="antigravity/gemini-3.6-flash-high"
            value={value.model}
          />
        )}
      </div>
    )
  }

  if (useFreeText) {
    return (
      <div className="flex flex-col gap-2">
        <div className="grid grid-cols-2 gap-2.5">
          {labeled(
            b.editor.providerCustom,
            <Input
              onChange={event =>
                onChange({
                  provider: event.target.value
                })
              }
              placeholder="omnirouter / inferx / 9router"
              value={value.provider}
            />
          )}
          {labeled(
            b.editor.modelCustom,
            <Input
              onChange={event =>
                onChange({
                  model: event.target.value
                })
              }
              placeholder="antigravity/gemini-3.6-flash-high"
              value={value.model}
            />
          )}
        </div>
        <Button
          className="h-6 self-start text-xs text-(--ui-text-tertiary)"
          onClick={() => setManualEntry(false)}
          size="sm"
          variant="ghost"
        >
          {b.editor.backToDropdowns}
        </Button>
      </div>
    )
  }

  const waitingForCatalog = Boolean(activeProvider && fallbackPending && lacksCatalog(activeProvider))
  // A pinned model the catalog does not list (a hand-typed id) must stay visible.
  const shownModels = value.model && !models.includes(value.model) ? [value.model, ...models] : models
  const unauthenticatedNote = activeProvider?.authenticated === false ? providerNote(b.editor, activeProvider) : ''

  return (
    <div className="flex flex-col gap-1.5">
      <div className="grid grid-cols-[1fr_1.4fr] gap-2.5">
        {labeled(
          t.settings.model.provider,
          <Select
            onValueChange={v => {
              // Any pick supersedes a pending "first model" — a manual-entry or
              // inherit choice must never get a borrowed model written into it later.
              setPendingFirstModel(null)

              if (v === NONE) {
                onChange({
                  provider: '',
                  model: ''
                })
              } else if (v === CUSTOM) {
                setManualEntry(true)
              } else {
                const prov = providers.find(p => p.slug === v)
                const provModels = modelIds(prov)
                const first = provModels[0] || ''
                setPendingFirstModel(!first && prov && fallbackPending && lacksCatalog(prov) ? v : null)
                onChange({
                  provider: v,
                  model: prov && provModels.includes(value.model) ? value.model : first
                })
              }
            }}
            value={activeProvider?.slug || value.provider || NONE}
          >
            <SelectTrigger className="h-8 rounded-md">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value={NONE}>{b.editor.inheritLaunch}</SelectItem>
              {providers.map(p => (
                <SelectItem key={p.slug} value={p.slug}>
                  {providerLabel(p, providers)}
                  {p.authenticated === false ? ` — ${b.editor.providerUnauthenticated}` : ''}
                </SelectItem>
              ))}
              <SelectItem value={CUSTOM}>{b.editor.enterManually}</SelectItem>
            </SelectContent>
          </Select>
        )}
        {labeled(
          t.settings.model.model,
          waitingForCatalog ? (
            <Input disabled placeholder={b.editor.modelLoading} value="" />
          ) : activeProvider && models.length > 0 ? (
            <Select
              onValueChange={v =>
                onChange({
                  model: v
                })
              }
              value={value.model || (shownModels[0] ?? '')}
            >
              <SelectTrigger className="h-8 rounded-md">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                {shownModels.map(m => (
                  <SelectItem key={m} value={m}>
                    {m}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          ) : (
            <Input
              onChange={event =>
                onChange({
                  model: event.target.value
                })
              }
              placeholder={
                placeholderModel === undefined ? b.editor.gatewayDefault : placeholderModel || b.editor.modelNameExample
              }
              value={value.model}
            />
          )
        )}
      </div>
      {unauthenticatedNote ? <p className="text-xs text-(--ui-text-tertiary)">{unauthenticatedNote}</p> : null}
    </div>
  )
}
