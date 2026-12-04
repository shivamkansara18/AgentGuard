export type RunStatus = 'running' | 'completed'
export type ScoreStatus = 'ok' | 'abstain' | 'unavailable'

export interface Score {
  id: number
  run_id: string
  seq: number
  model_version: string
  feature_version: string
  calibrated_risk: number | null
  uncertainty: number | null
  ood: boolean
  status: ScoreStatus
  recommendation: string
  reasons: { code: string; event_ids: string[] }[]
  latency_ms: number
  created_at: string
}

export interface RunSummary {
  run_id: string
  framework: string
  domain: string
  mode: string
  schema_version: string
  status: RunStatus
  synthetic: boolean
  created_at: string
  updated_at: string
  outcome: 'success' | 'failure' | 'unknown' | null
}

export interface RunDetail extends RunSummary {
  task_text: string
  outcome_provenance: string | null
  current_score: Score | null
}

export interface RunEvent {
  event_id: string
  seq: number
  kind: string
  actor: string
  status: string
  tool_name: string | null
  call_id: string | null
  action_text: string | null
  observation_text: string | null
}

export interface RunListResponse {
  items: RunSummary[]
  limit: number
  offset: number
}

export interface DashboardSummary {
  total_runs: number
  labeled_runs: number
  successful_runs: number
  failed_runs: number
  success_rate: number | null
  scored_runs: number
  alerting_runs: number
  alert_rate: number | null
  score_count: number
  unavailable_scores: number
  domains: string[]
  median_latency_ms: number | null
  p95_latency_ms: number | null
  model_versions: { model_version: string; run_count: number }[]
}

export interface ModelsResponse {
  loaded: { model_version: string; feature_version: string }[]
  status: 'ready' | 'unavailable'
}

export interface TemporalReport {
  available: boolean
  reason?: string
  report_id?: string
  report_sha256?: string
  primary_metric?: string
  test?: {
    trace_count: number
    group_count: number
    nonterminal_labeled_prefixes: number
  }
  models?: {
    name: string
    validation_average_precision: number
    test: {
      average_precision: number
      roc_auc: number
      brier_score: number
      f1: number
      precision: number
      recall: number
      prefix_count: number
      trace_count: number
      group_count: number
      repository_bootstrap_95_ci?: [number, number]
    }
  }[]
  limitations?: string[]
}

export interface ReplayResponse {
  replay_id: string
  run_id: string
  status: 'running' | 'paused' | 'completed' | 'failed'
  cursor: number
  total_events: number
  speed: number
  synthetic: boolean
  updated_at: string
}

export interface CreateReplayResponse {
  replay_id: string
  run_id: string
  status: 'running'
  synthetic: true
}
