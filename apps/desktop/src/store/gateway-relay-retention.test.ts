// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

// Bot-relay socket retention (#93594): the desktop bot relay RPCs every
// registered connection on its drain loop through requestGatewayForAgent's
// per-request lease. With nothing else holding the entry, the refcount hit 0
// after every tick and the pooled socket was disposed — a fresh WebSocket
// dial + teardown per registered connection every 4 seconds, flooding the
// gateway logs with connect/disconnect pairs. retainGatewayForRelay pins the
// route's pooled entry for the relay's active lifetime; releasing (stopBotRelay
// / plugin dispose) restores dispose-at-refcount-0. Local registry routes are
// pinned the same way (see the local describe below).

const gatewayMocks = vi.hoisted(() => ({
  constructions: 0,
  instances: [] as { close: ReturnType<typeof vi.fn> }[],
  connect: vi.fn(async (_wsUrl: string): Promise<void> => undefined),
  setConnection: vi.fn(),
  setGatewayState: vi.fn()
}))

vi.mock('@/hermes', () => ({
  setApiRequestConnection: vi.fn(),
  HermesGateway: class {
    connectionState = 'closed'
    constructor() {
      gatewayMocks.constructions += 1
      gatewayMocks.instances.push(this)
    }
    connect = async (wsUrl: string): Promise<void> => {
      await gatewayMocks.connect(wsUrl)
      this.connectionState = 'open'
    }
    close = vi.fn((): void => {
      this.connectionState = 'closed'
    })
    request = async (): Promise<unknown> => ({})
    onEvent = vi.fn(() => () => {})
    onState = vi.fn(() => () => {})
  }
}))
vi.mock('@/store/session', () => ({
  setConnection: gatewayMocks.setConnection,
  setGatewayState: gatewayMocks.setGatewayState
}))
vi.mock('@/store/notify-baseline', () => ({ markNativeNotifyBaseline: vi.fn() }))

const {
  closeSecondaryGateways,
  configureGatewayRegistry,
  pruneSecondaryGateways,
  requestGatewayForAgent,
  reconnectSecondaryGateways,
  retainGatewayForRelay,
  retireLocalProfileGateways,
  setPrimaryGateway,
  setPrimaryGatewayConnectionId
} = await import('./gateway')

const agentConn = {
  authMode: 'token',
  baseUrl: 'https://homelab.invalid',
  mode: 'remote',
  profile: 'research',
  token: 'fake-test-token',
  wsUrl: 'wss://homelab.invalid/api/ws?token=fake-test-token'
}

const localConn = {
  baseUrl: 'http://127.0.0.1:9120',
  mode: 'local',
  profile: 'research',
  token: 'fake-test-token',
  wsUrl: 'ws://127.0.0.1:9120/api/ws?token=fake-test-token'
}

const settle = (): Promise<void> => new Promise(resolve => setTimeout(resolve, 20))

function installDesktop(): void {
  ;(window as unknown as { hermesDesktop: unknown }).hermesDesktop = {
    getConnection: vi.fn(async () => agentConn),
    getConnectionFor: vi.fn(async ({ connectionId }: { connectionId: string }) =>
      connectionId === 'local' ? localConn : agentConn
    )
  }
}

beforeEach(() => {
  configureGatewayRegistry({ onEvent: vi.fn() })
  setPrimaryGateway({ connectionState: 'open' } as never, 'default')
  installDesktop()
  gatewayMocks.constructions = 0
  gatewayMocks.instances.length = 0
})

afterEach(() => {
  closeSecondaryGateways()
  setPrimaryGatewayConnectionId(null, null)
  vi.clearAllMocks()
  delete (window as unknown as { hermesDesktop?: unknown }).hermesDesktop
})

describe('bot-relay gateway retention (#93594)', () => {
  it('a retained relay route holds ONE persistent socket across multiple drain ticks', async () => {
    const release = retainGatewayForRelay('homelab', 'research')

    for (let tick = 0; tick < 5; tick += 1) {
      await requestGatewayForAgent('homelab', 'research', 'bot_relay.outbox.drain', {})
    }

    expect(gatewayMocks.constructions).toBe(1)
    expect(gatewayMocks.connect).toHaveBeenCalledTimes(1)

    release()
  })

  it('release (stopBotRelay) drops retention: the socket is disposed and the next tick redials', async () => {
    const release = retainGatewayForRelay('homelab', 'research')

    await requestGatewayForAgent('homelab', 'research', 'bot_relay.outbox.drain', {})
    expect(gatewayMocks.constructions).toBe(1)

    release()

    // With retention gone (and no in-flight lease), the entry was disposed —
    // a later drain tick constructs a fresh gateway again.
    await requestGatewayForAgent('homelab', 'research', 'bot_relay.outbox.drain', {})
    expect(gatewayMocks.constructions).toBe(2)
  })

  it('release is once-only and counted: double-release cannot strip a second retainer', async () => {
    const first = retainGatewayForRelay('homelab', 'research')
    const second = retainGatewayForRelay('homelab', 'research')

    first()
    first() // once-only: must not decrement again

    await requestGatewayForAgent('homelab', 'research', 'bot_relay.outbox.drain', {})
    await requestGatewayForAgent('homelab', 'research', 'bot_relay.outbox.drain', {})
    expect(gatewayMocks.constructions).toBe(1)

    second()
  })

  it('the live-work pruner does not evict a relay-retained route between ticks', async () => {
    const release = retainGatewayForRelay('homelab', 'research')

    await requestGatewayForAgent('homelab', 'research', 'bot_relay.outbox.drain', {})

    // Empty keep-set: everything idle is evictable — except the relay pin.
    pruneSecondaryGateways(new Set())

    await requestGatewayForAgent('homelab', 'research', 'bot_relay.outbox.drain', {})
    expect(gatewayMocks.constructions).toBe(1)

    release()

    // After release the same prune reclaims it.
    pruneSecondaryGateways(new Set())
    await requestGatewayForAgent('homelab', 'research', 'bot_relay.outbox.drain', {})
    expect(gatewayMocks.constructions).toBe(2)
  })

  it('a null/legacy source id is not a registry route: retention is a no-op', () => {
    const release = retainGatewayForRelay(null, 'research')

    expect(gatewayMocks.constructions).toBe(0)

    release()
  })
})

// Local registry routes are pinned like remote ones. The old exemption guarded a Desktop-owned
// idle reaper that no longer exists: every local profile attaches to the one host gateway, whose
// lifetime does not depend on renderer pins, so an unpinned local route only paid a dial and a
// teardown per tick (a `client.hello` cut before its reply on the host gateway, every 60s).
describe('bot-relay gateway retention on local routes', () => {
  it('a retained local route holds ONE persistent socket across ticks', async () => {
    const release = retainGatewayForRelay('local', 'research')

    for (let tick = 0; tick < 5; tick += 1) {
      await requestGatewayForAgent('local', 'research', 'profiles.list', {})
    }

    expect(gatewayMocks.constructions).toBe(1)
    expect(gatewayMocks.connect).toHaveBeenCalledTimes(1)

    release()
  })

  it('release drops the local pin: the next tick redials', async () => {
    const release = retainGatewayForRelay('local', 'research')

    await requestGatewayForAgent('local', 'research', 'profiles.list', {})
    release()
    await requestGatewayForAgent('local', 'research', 'profiles.list', {})

    expect(gatewayMocks.constructions).toBe(2)
  })

  it('retireLocalProfileGateways still closes a relay-leased local socket', async () => {
    const release = retainGatewayForRelay('local', 'research')

    await requestGatewayForAgent('local', 'research', 'profiles.list', {})
    expect(gatewayMocks.instances[0].close).not.toHaveBeenCalled()

    retireLocalProfileGateways('research')
    expect(gatewayMocks.instances[0].close).toHaveBeenCalledOnce()

    // Releasing the dead entry's lease neither throws nor reopens anything.
    release()
    reconnectSecondaryGateways()
    await settle()
    expect(gatewayMocks.constructions).toBe(1)
    expect(gatewayMocks.connect).toHaveBeenCalledTimes(1)
  })

  it('the primary profile route rides the primary socket: no pin, no second socket to the host gateway', () => {
    setPrimaryGateway({ connectionState: 'open' } as never, 'research')
    setPrimaryGatewayConnectionId('local', 'local', 'research')

    const release = retainGatewayForRelay('local', 'research')

    reconnectSecondaryGateways()
    expect(gatewayMocks.constructions).toBe(0)

    release()
  })

  it('a route that rides the primary backend leaves no undialed pinned entry for a wake to dial', async () => {
    const request = vi.fn(async () => ({}))
    setPrimaryGateway({ connectionState: 'open', request } as never, 'default')
    setPrimaryGatewayConnectionId('local', 'local', 'default')
    ;(window as unknown as { hermesDesktop: { getConnectionFor: unknown } }).hermesDesktop.getConnectionFor = vi.fn(
      async () => ({ ...localConn, sharedPrimary: true })
    )

    // The relay pins before its first request can learn the route rides the primary socket.
    const release = retainGatewayForRelay('local', 'research')

    await requestGatewayForAgent('local', 'research', 'profiles.list', {})
    expect(request).toHaveBeenCalledOnce()

    reconnectSecondaryGateways({ forceOpenSockets: true })
    await settle()
    expect(gatewayMocks.connect).not.toHaveBeenCalled()

    release()
  })
})
