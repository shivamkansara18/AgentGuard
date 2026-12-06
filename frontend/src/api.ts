import type {
  CreateReplayResponse,
  DashboardSummary,
  ModelsResponse,
  ReplayResponse,
  RunDetail,
  RunEvent,
  RunListResponse,
  SandboxExperimentsResponse,
  StoredSandboxExperiment,
  Score,
  TemporalReport,
} from './types'

const apiBase = (import.meta.env.VITE_API_BASE_URL ?? '').replace(/\/$/, '')

export function apiUrl(path: string): string {
  return `${apiBase}${path}`
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(apiUrl(path), {
    ...init,
    headers: {
      Accept: 'application/json',
      ...(init?.body ? { 'Content-Type': 'application/json' } : {}),
      ...init?.headers,
    },
  })

  if (!response.ok) {
    const body = await response.text()
    let message = body || response.statusText
    try {
      const parsed: unknown = JSON.parse(body)
      if (
        typeof parsed === 'object' &&
        parsed !== null &&
        'detail' in parsed &&
        typeof parsed.detail === 'string'
      ) {
        message = parsed.detail
      }
    } catch {
      message = body || response.statusText
    }
    throw new Error(`AgentGuard API ${response.status}: ${message}`)
  }
  return (await response.json()) as T
}

export interface RunQuery {
  limit: number
  offset: number
  search?: string
  status?: string
  domain?: string
  modelVersion?: string
  since?: string
}

export function getRuns(query: RunQuery): Promise<RunListResponse> {
  const params = new URLSearchParams({
    limit: String(query.limit),
    offset: String(query.offset),
  })
  if (query.search) params.set('search', query.search)
  if (query.status) params.set('status', query.status)
  if (query.domain) params.set('domain', query.domain)
  if (query.modelVersion) params.set('model_version', query.modelVersion)
  if (query.since) params.set('since', query.since)
  return request(`/v1/runs?${params}`)
}

export function getDashboardSummary(since?: string): Promise<DashboardSummary> {
  const params = since ? `?since=${encodeURIComponent(since)}` : ''
  return request(`/v1/metrics/summary${params}`)
}

export function getModels(): Promise<ModelsResponse> {
  return request('/v1/models')
}

export function getTemporalReport(): Promise<TemporalReport> {
  return request('/v1/reports/temporal')
}

export function getSandboxExperiments(limit = 5): Promise<SandboxExperimentsResponse> {
  return request(`/v1/experiments?limit=${limit}&offset=0`)
}

export function createSandboxExperiment(input: {
  runs: number
  seed: number
  fault_rate: number
}): Promise<StoredSandboxExperiment> {
  return request('/v1/experiments/sandbox', {
    method: 'POST',
    body: JSON.stringify(input),
  })
}

export function getRun(runId: string): Promise<RunDetail> {
  return request(`/v1/runs/${encodeURIComponent(runId)}`)
}

export async function getRunEvents(runId: string): Promise<RunEvent[]> {
  const result = await request<{ items: RunEvent[] }>(
    `/v1/runs/${encodeURIComponent(runId)}/events`,
  )
  return result.items
}

export async function getRunScores(runId: string): Promise<Score[]> {
  const result = await request<{ items: Score[] }>(
    `/v1/runs/${encodeURIComponent(runId)}/scores`,
  )
  return result.items
}

export function createReplay(
  taskText: string,
  events: Omit<RunEvent, 'source_index'>[],
  speed = 1,
): Promise<CreateReplayResponse> {
  return request('/v1/replays', {
    method: 'POST',
    body: JSON.stringify({
      task_text: taskText,
      framework: 'agentguard_dashboard_fixture',
      domain: 'synthetic_demo',
      events,
      speed,
    }),
  })
}

export function getReplay(replayId: string): Promise<ReplayResponse> {
  return request(`/v1/replays/${encodeURIComponent(replayId)}`)
}

export function controlReplay(
  replayId: string,
  action: 'pause' | 'resume' | 'step' | 'seek' | 'speed',
  value?: number,
): Promise<ReplayResponse> {
  const body: { action: string; cursor?: number; speed?: number } = { action }
  if (action === 'seek') body.cursor = value
  if (action === 'speed') body.speed = value
  return request(`/v1/replays/${encodeURIComponent(replayId)}/control`, {
    method: 'POST',
    body: JSON.stringify(body),
  })
}
