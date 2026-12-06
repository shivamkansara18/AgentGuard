import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import type { FormEvent, RefObject } from 'react'
import {
  apiUrl,
  createSandboxExperiment,
  controlReplay,
  createReplay,
  getSandboxExperiments,
  getDashboardSummary,
  getModels,
  getReplay,
  getRun,
  getRunEvents,
  getRuns,
  getRunScores,
  getTemporalReport,
} from './api'
import type {
  DashboardSummary,
  ModelsResponse,
  ReplayResponse,
  RunDetail,
  RunEvent,
  RunStatus,
  RunSummary,
  Score,
  SandboxExperimentReport,
  StoredSandboxExperiment,
  TemporalReport,
} from './types'
import './App.css'

type Page = 'overview' | 'runs' | 'replay' | 'experiments' | 'sandbox'
type Range = '24h' | '7d' | '30d' | 'all'

const pageTitles: Record<Page, { title: string; subtitle: string }> = {
  overview: {
    title: 'Runtime overview',
    subtitle: 'A live view of persisted AgentGuard runs and monitor decisions.',
  },
  runs: {
    title: 'Run explorer',
    subtitle: 'Search sanitized runs, inspect evidence, and follow risk over time.',
  },
  replay: {
    title: 'Replay lab',
    subtitle: 'Step through explicitly synthetic event fixtures without executing tools.',
  },
  experiments: {
    title: 'Evaluation reports',
    subtitle: 'Review checksummed offline model results and their limitations.',
  },
  sandbox: {
    title: 'Sandbox lab',
    subtitle: 'Run bounded recovery experiments in the isolated synthetic simulator.',
  },
}

const pageSize = 10

function sinceForRange(range: Range): string | undefined {
  if (range === 'all') return undefined
  const duration = {
    '24h': 24 * 60 * 60 * 1000,
    '7d': 7 * 24 * 60 * 60 * 1000,
    '30d': 30 * 24 * 60 * 60 * 1000,
  }[range]
  return new Date(Date.now() - duration).toISOString()
}

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : 'Unexpected dashboard error.'
}

function formatPercent(value: number | null): string {
  return value === null ? '—' : `${(value * 100).toFixed(1)}%`
}

function formatLatency(value: number | null): string {
  return value === null ? '—' : `${value.toFixed(1)} ms`
}

function formatTimestamp(value: string): string {
  const date = new Date(value)
  return Number.isNaN(date.valueOf())
    ? value
    : new Intl.DateTimeFormat(undefined, {
        dateStyle: 'medium',
        timeStyle: 'short',
      }).format(date)
}

function outcomeLabel(run: Pick<RunSummary, 'status' | 'outcome'>): string {
  if (run.status === 'running') return 'In progress'
  if (!run.outcome || run.outcome === 'unknown') return 'Unlabeled'
  return run.outcome === 'success' ? 'Success' : 'Failure'
}

function App() {
  const [page, setPage] = useState<Page>('overview')
  const [range, setRange] = useState<Range>('7d')
  const [summary, setSummary] = useState<DashboardSummary | null>(null)
  const [models, setModels] = useState<ModelsResponse | null>(null)
  const [runs, setRuns] = useState<RunSummary[]>([])
  const [searchInput, setSearchInput] = useState('')
  const [search, setSearch] = useState('')
  const [statusFilter, setStatusFilter] = useState('')
  const [domainFilter, setDomainFilter] = useState('')
  const [modelFilter, setModelFilter] = useState('')
  const [offset, setOffset] = useState(0)
  const [loading, setLoading] = useState(true)
  const [refreshing, setRefreshing] = useState(false)
  const [apiError, setApiError] = useState<string | null>(null)
  const [selectedRunId, setSelectedRunId] = useState<string | null>(null)
  const searchRef = useRef<HTMLInputElement>(null)
  const searchTimer = useRef<number | null>(null)
  const since = useMemo(() => sinceForRange(range), [range])

  useEffect(() => {
    const handleShortcut = (event: KeyboardEvent) => {
      if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === 'k') {
        event.preventDefault()
        setPage('runs')
        window.setTimeout(() => searchRef.current?.focus(), 0)
      }
    }
    window.addEventListener('keydown', handleShortcut)
    return () => window.removeEventListener('keydown', handleShortcut)
  }, [])

  useEffect(
    () => () => {
      if (searchTimer.current !== null) window.clearTimeout(searchTimer.current)
    },
    [],
  )

  const updateSearch = (value: string) => {
    setSearchInput(value)
    if (searchTimer.current !== null) window.clearTimeout(searchTimer.current)
    searchTimer.current = window.setTimeout(() => {
      setSearch(value.trim())
      setOffset(0)
    }, 250)
  }

  const fetchDashboard = useCallback(async () => {
    const [nextSummary, nextRuns, nextModels] = await Promise.all([
      getDashboardSummary(since),
      getRuns({
        limit: pageSize,
        offset,
        search,
        status: statusFilter,
        domain: domainFilter,
        modelVersion: modelFilter,
        since,
      }),
      getModels(),
    ])
    return { summary: nextSummary, runs: nextRuns.items, models: nextModels }
  }, [domainFilter, modelFilter, offset, search, since, statusFilter])

  const applyDashboard = useCallback(
    (data: { summary: DashboardSummary; runs: RunSummary[]; models: ModelsResponse }) => {
      setSummary(data.summary)
      setRuns(data.runs)
      setModels(data.models)
      setApiError(null)
    },
    [],
  )

  const loadDashboard = useCallback(async () => {
    try {
      applyDashboard(await fetchDashboard())
    } catch (error) {
      setApiError(errorMessage(error))
    } finally {
      setLoading(false)
    }
  }, [applyDashboard, fetchDashboard])

  const refresh = useCallback(async () => {
    setRefreshing(true)
    try {
      await loadDashboard()
    } finally {
      setRefreshing(false)
    }
  }, [loadDashboard])

  useEffect(() => {
    let active = true
    const load = () => {
      void fetchDashboard()
        .then((data) => {
          if (active) applyDashboard(data)
        })
        .catch((error: unknown) => {
          if (active) setApiError(errorMessage(error))
        })
        .finally(() => {
          if (active) setLoading(false)
        })
    }
    load()
    const timer = window.setInterval(load, 20_000)
    return () => {
      active = false
      window.clearInterval(timer)
    }
  }, [applyDashboard, fetchDashboard])

  const title = pageTitles[page]
  const openRun = (runId: string) => setSelectedRunId(runId)

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <a
          aria-label="AgentGuard home"
          className="brand"
          href="#overview"
          onClick={(event) => {
            event.preventDefault()
            setPage('overview')
          }}
        >
          <span className="brand-mark" aria-hidden="true">
            <svg viewBox="0 0 32 32" fill="none">
              <path
                d="M16 3 27 7v8c0 7.3-4.8 12.1-11 14C9.8 27.1 5 22.3 5 15V7l11-4Z"
                stroke="currentColor"
                strokeWidth="1.8"
              />
              <path
                d="m11.5 16 3 3 6.5-7"
                stroke="currentColor"
                strokeWidth="1.8"
                strokeLinecap="round"
                strokeLinejoin="round"
              />
            </svg>
          </span>
          <span>
            <strong>AgentGuard</strong>
            <small>Runtime monitor</small>
          </span>
        </a>

        <div className="nav-caption">WORKSPACE</div>
        <nav className="primary-nav" aria-label="Workspace">
          <NavButton
            active={page === 'overview'}
            icon="◫"
            label="Overview"
            onClick={() => setPage('overview')}
          />
          <NavButton
            active={page === 'runs'}
            icon="≋"
            label="Run explorer"
            onClick={() => setPage('runs')}
          />
          <NavButton
            active={page === 'replay'}
            icon="▷"
            label="Replay lab"
            onClick={() => setPage('replay')}
          />
          <NavButton
            active={page === 'experiments'}
            icon="⌁"
            label="Evaluation reports"
            onClick={() => setPage('experiments')}
          />
          <NavButton
            active={page === 'sandbox'}
            icon="◇"
            label="Sandbox lab"
            onClick={() => setPage('sandbox')}
          />
        </nav>

        <div className="sidebar-bottom">
          <div className="sidebar-note">
            <span className="note-dot" />
            <div>
              <strong>Local-first monitor</strong>
              <p>Predictions are signals, not proof.</p>
            </div>
          </div>
          <div className="sidebar-version">AGENTGUARD · PHASE 7</div>
        </div>
      </aside>

      <main className="main-shell">
        <header className="topbar">
          <div className="breadcrumbs">
            <span>Workspace</span>
            <span className="crumb-separator">/</span>
            <strong>{title.title}</strong>
          </div>
          <div className="topbar-right">
            <div className={`connection-pill ${apiError ? 'is-error' : ''}`}>
              <span className="connection-dot" />
            {apiError ? 'API unavailable' : summary ? 'API connected' : 'Connecting'}
            </div>
            <button
              className="icon-button refresh-button"
              type="button"
              aria-label="Refresh dashboard data"
              disabled={refreshing}
              onClick={() => void refresh()}
            >
              <span className={refreshing ? 'refresh-glyph is-spinning' : 'refresh-glyph'}>
                ↻
              </span>
            </button>
            <div className="avatar" aria-label="Local workspace">
              AG
            </div>
          </div>
        </header>

        <div className="page-content">
          {apiError && (
            <div className="alert-banner" role="alert">
              <span className="alert-icon">!</span>
              <div>
                <strong>Could not load live dashboard data</strong>
                <p>{apiError}</p>
              </div>
              <button className="text-button" type="button" onClick={() => void refresh()}>
                Retry
              </button>
            </div>
          )}

          <div className="page-heading">
            <div>
              <div className="eyebrow">OBSERVABILITY / {page.toUpperCase()}</div>
              <h1>{title.title}</h1>
              <p>{title.subtitle}</p>
            </div>
            {(page === 'overview' || page === 'runs') && (
              <label className="range-control">
                <span>Time window</span>
                <select
                  aria-label="Time window"
                  value={range}
                  onChange={(event) => {
                    setRange(event.target.value as Range)
                    setOffset(0)
                  }}
                >
                  <option value="24h">Last 24 hours</option>
                  <option value="7d">Last 7 days</option>
                  <option value="30d">Last 30 days</option>
                  <option value="all">All time</option>
                </select>
              </label>
            )}
          </div>

          {loading && !summary ? (
            <LoadingState label="Connecting to the local AgentGuard API…" />
          ) : (
            <>
              {(page === 'overview' || page === 'runs') && summary && (
                <div className="api-state-row">
                  <div className="service-state">
                    <span className="service-state-dot" />
                    <span>Service is live</span>
                  </div>
                  <span className="state-divider" />
                  <span className={models?.status === 'ready' ? 'model-ready' : 'model-unavailable'}>
                    <span className="model-indicator" />
                    {models?.status === 'ready'
                      ? `${models.loaded[0]?.model_version ?? 'Model ready'}`
                      : 'No model loaded'}
                  </span>
                  <span className="state-hint">
                    {models?.status === 'ready'
                      ? 'Scores are versioned and persisted'
                      : 'Events persist; scores remain unavailable'}
                  </span>
                </div>
              )}

              {page === 'overview' && summary && (
                <OverviewPage
                  summary={summary}
                  runs={runs.slice(0, 5)}
                  onOpenRun={openRun}
                  onViewAll={() => setPage('runs')}
                />
              )}
              {page === 'runs' && summary && (
                <RunsPage
                  summary={summary}
                  runs={runs}
                  searchInput={searchInput}
                  statusFilter={statusFilter}
                  domainFilter={domainFilter}
                  modelFilter={modelFilter}
                  offset={offset}
                  searchRef={searchRef}
                  onSearch={updateSearch}
                  onStatus={setStatusFilter}
                  onDomain={setDomainFilter}
                  onModel={setModelFilter}
                  onPage={setOffset}
                  onOpenRun={openRun}
                />
              )}
              {page === 'replay' && <ReplayPage />}
              {page === 'experiments' && <ExperimentsPage />}
              {page === 'sandbox' && <SandboxPage />}
            </>
          )}
        </div>
      </main>

      {selectedRunId && (
        <RunDetailDrawer
          key={selectedRunId}
          runId={selectedRunId}
          onClose={() => setSelectedRunId(null)}
        />
      )}
    </div>
  )
}

function NavButton({
  active,
  icon,
  label,
  onClick,
}: {
  active: boolean
  icon: string
  label: string
  onClick: () => void
}) {
  return (
    <button
      className={`nav-item ${active ? 'is-active' : ''}`}
      type="button"
      aria-label={label}
      aria-current={active ? 'page' : undefined}
      onClick={onClick}
    >
      <span className="nav-icon" aria-hidden="true">
        {icon}
      </span>
      <span>{label}</span>
      {label === 'Run explorer' && <span className="nav-shortcut">⌘ K</span>}
    </button>
  )
}

function OverviewPage({
  summary,
  runs,
  onOpenRun,
  onViewAll,
}: {
  summary: DashboardSummary
  runs: RunSummary[]
  onOpenRun: (id: string) => void
  onViewAll: () => void
}) {
  const unlabeledRuns = Math.max(
    0,
    summary.total_runs - summary.successful_runs - summary.failed_runs,
  )
  return (
    <>
      <section className="metric-grid" aria-label="Run metrics">
        <MetricCard
          label="Total runs"
          value={summary.total_runs.toLocaleString()}
          detail={`${summary.labeled_runs.toLocaleString()} independently labeled`}
          icon="◫"
          accent="blue"
        />
        <MetricCard
          label="Success rate"
          value={formatPercent(summary.success_rate)}
          detail={
            summary.labeled_runs
              ? `${summary.successful_runs} / ${summary.labeled_runs} finalized runs`
              : 'No finalized outcomes in this window'
          }
          icon="✓"
          accent="green"
        />
        <MetricCard
          label="Alerting runs"
          value={formatPercent(summary.alert_rate)}
          detail={
            summary.scored_runs
              ? `${summary.alerting_runs} / ${summary.scored_runs} scored runs`
              : 'No model-scored runs in this window'
          }
          icon="⌁"
          accent="amber"
        />
        <MetricCard
          label="Monitor latency"
          value={formatLatency(summary.median_latency_ms)}
          detail={`p95 ${formatLatency(summary.p95_latency_ms)}`}
          icon="◷"
          accent="violet"
        />
        <MetricCard
          label="Unavailable scores"
          value={summary.unavailable_scores.toLocaleString()}
          detail={`${summary.score_count.toLocaleString()} persisted score records`}
          icon="!"
          accent="red"
        />
      </section>

      <section className="overview-grid">
        <article className="panel distribution-panel">
          <div className="panel-heading">
            <div>
              <div className="eyebrow">OUTCOME COVERAGE</div>
              <h2>Run outcomes</h2>
            </div>
            <span className="panel-caption">Finalized labels only</span>
          </div>
          <div className="outcome-numbers">
            <div>
              <strong>{summary.successful_runs}</strong>
              <span>Success</span>
            </div>
            <div>
              <strong>{summary.failed_runs}</strong>
              <span>Failure</span>
            </div>
            <div>
              <strong>{unlabeledRuns}</strong>
              <span>Unlabeled</span>
            </div>
          </div>
          <div
            className="outcome-bar"
            role="img"
            aria-label={`${summary.successful_runs} successes, ${summary.failed_runs} failures, ${unlabeledRuns} unlabeled runs`}
          >
            <span
              className="outcome-success"
              style={{ width: `${barPercent(summary.successful_runs, summary.total_runs)}%` }}
            />
            <span
              className="outcome-failure"
              style={{ width: `${barPercent(summary.failed_runs, summary.total_runs)}%` }}
            />
            <span
              className="outcome-unknown"
              style={{ width: `${barPercent(unlabeledRuns, summary.total_runs)}%` }}
            />
          </div>
          <div className="legend-row">
            <span><i className="legend-dot green" />Successful</span>
            <span><i className="legend-dot red" />Failed</span>
            <span><i className="legend-dot gray" />Unknown / active</span>
          </div>
          <p className="muted-note">
            Outcomes are stored separately and shown only after independent
            finalization. They are never model inputs.
          </p>
        </article>

        <article className="panel model-panel">
          <div className="panel-heading">
            <div>
              <div className="eyebrow">MODEL TRACEABILITY</div>
              <h2>Loaded versions</h2>
            </div>
            <span className="panel-caption">{summary.model_versions.length} in window</span>
          </div>
          {summary.model_versions.length ? (
            <div className="model-version-list">
              {summary.model_versions.map((model) => (
                <div className="model-version-row" key={model.model_version}>
                  <span className="model-version-icon">M</span>
                  <div className="model-version-copy">
                    <strong>{model.model_version}</strong>
                    <span>{model.run_count} run{model.run_count === 1 ? '' : 's'} scored</span>
                  </div>
                  <span className="tag tag-neutral">versioned</span>
                </div>
              ))}
            </div>
          ) : (
            <EmptyState
              compact
              title="No scored model versions"
              message="Versions appear here when the monitor persists model scores."
            />
          )}
          <div className="model-footnote">
            <span className="status-pulse" />
            <span>Risk scores are forecasts, not safety guarantees.</span>
          </div>
        </article>
      </section>

      <section className="panel recent-panel">
        <div className="panel-heading">
          <div>
            <div className="eyebrow">LATEST ACTIVITY</div>
            <h2>Recent runs</h2>
          </div>
          <button className="text-button" type="button" onClick={onViewAll}>
            View run explorer <span aria-hidden="true">→</span>
          </button>
        </div>
        <RunTable runs={runs} onOpenRun={onOpenRun} />
      </section>
    </>
  )
}

function barPercent(value: number, total: number): number {
  return total ? (value / total) * 100 : 0
}

function MetricCard({
  label,
  value,
  detail,
  icon,
  accent,
}: {
  label: string
  value: string
  detail: string
  icon: string
  accent: string
}) {
  return (
    <article className="metric-card">
      <div className="metric-card-top">
        <span className="metric-label">{label}</span>
        <span className={`metric-icon ${accent}`} aria-hidden="true">{icon}</span>
      </div>
      <strong className="metric-value">{value}</strong>
      <span className="metric-detail">{detail}</span>
    </article>
  )
}

function RunsPage({
  summary,
  runs,
  searchInput,
  statusFilter,
  domainFilter,
  modelFilter,
  offset,
  searchRef,
  onSearch,
  onStatus,
  onDomain,
  onModel,
  onPage,
  onOpenRun,
}: {
  summary: DashboardSummary
  runs: RunSummary[]
  searchInput: string
  statusFilter: string
  domainFilter: string
  modelFilter: string
  offset: number
  searchRef: RefObject<HTMLInputElement | null>
  onSearch: (value: string) => void
  onStatus: (value: string) => void
  onDomain: (value: string) => void
  onModel: (value: string) => void
  onPage: (value: number) => void
  onOpenRun: (id: string) => void
}) {
  const from = runs.length ? offset + 1 : 0
  const to = offset + runs.length
  return (
    <section className="panel explorer-panel">
      <div className="explorer-toolbar">
        <label className="search-field">
          <span aria-hidden="true">⌕</span>
          <input
            ref={searchRef}
            id="run-search"
            aria-label="Search runs"
            placeholder="Search task, framework, or domain…"
            value={searchInput}
            onChange={(event) => onSearch(event.target.value)}
          />
          <kbd>⌘ K</kbd>
        </label>
        <label className="filter-field">
          <span>Status</span>
          <select
            aria-label="Filter by status"
            value={statusFilter}
            onChange={(event) => {
              onStatus(event.target.value)
              onPage(0)
            }}
          >
            <option value="">All statuses</option>
            <option value="running">In progress</option>
            <option value="completed">Completed</option>
          </select>
        </label>
        <label className="filter-field">
          <span>Domain</span>
          <select
            aria-label="Filter by domain"
            value={domainFilter}
            onChange={(event) => {
              onDomain(event.target.value)
              onPage(0)
            }}
          >
            <option value="">All domains</option>
            {summary.domains.map((domain) => (
              <option key={domain} value={domain}>{domain}</option>
            ))}
          </select>
        </label>
        <label className="filter-field model-filter">
          <span>Model version</span>
          <select
            aria-label="Filter by model version"
            value={modelFilter}
            onChange={(event) => {
              onModel(event.target.value)
              onPage(0)
            }}
          >
            <option value="">All model versions</option>
            {summary.model_versions.map((model) => (
              <option key={model.model_version} value={model.model_version}>
                {model.model_version}
              </option>
            ))}
          </select>
        </label>
      </div>
      <RunTable runs={runs} onOpenRun={onOpenRun} />
      <div className="pagination">
        <span>
          Showing {from}–{to} · {summary.total_runs} runs in selected window
        </span>
        <div>
          <button
            className="secondary-button"
            type="button"
            disabled={offset === 0}
            onClick={() => onPage(Math.max(0, offset - pageSize))}
          >
            Previous
          </button>
          <button
            className="secondary-button"
            type="button"
            disabled={runs.length < pageSize}
            onClick={() => onPage(offset + pageSize)}
          >
            Next
          </button>
        </div>
      </div>
    </section>
  )
}

function RunTable({
  runs,
  onOpenRun,
}: {
  runs: RunSummary[]
  onOpenRun: (id: string) => void
}) {
  if (!runs.length) {
    return (
      <EmptyState
        title="No runs match this view"
        message="Runs will appear here after agents send events to the local monitor."
      />
    )
  }
  return (
    <div className="table-scroll">
      <table className="run-table">
        <thead>
          <tr>
            <th>Run</th>
            <th>Domain</th>
            <th>Framework</th>
            <th>Status</th>
            <th>Outcome</th>
            <th>Updated</th>
            <th><span className="sr-only">Open run</span></th>
          </tr>
        </thead>
        <tbody>
          {runs.map((run) => (
            <tr key={run.run_id}>
              <td>
                <div className="run-identity">
                  <span className={`run-glyph ${run.synthetic ? 'synthetic' : ''}`}>
                    {run.synthetic ? 'S' : 'R'}
                  </span>
                  <span>
                    <strong>{run.run_id.slice(0, 12)}</strong>
                    <small>{run.synthetic ? 'Synthetic fixture' : 'Observed run'}</small>
                  </span>
                </div>
              </td>
              <td>{run.domain}</td>
              <td>{run.framework}</td>
              <td><StatusTag status={run.status} /></td>
              <td><OutcomeTag run={run} /></td>
              <td className="date-cell">{formatTimestamp(run.updated_at)}</td>
              <td>
                <button
                  className="row-open-button"
                  type="button"
                  aria-label={`Open run ${run.run_id}`}
                  onClick={() => onOpenRun(run.run_id)}
                >
                  →
                </button>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

function StatusTag({ status }: { status: RunStatus }) {
  return (
    <span className={`tag ${status === 'running' ? 'tag-running' : 'tag-completed'}`}>
      <i />
      {status === 'running' ? 'In progress' : 'Completed'}
    </span>
  )
}

function OutcomeTag({ run }: { run: Pick<RunSummary, 'status' | 'outcome'> }) {
  const label = outcomeLabel(run)
  const kind =
    label === 'Success' ? 'tag-success' : label === 'Failure' ? 'tag-failure' : 'tag-neutral'
  return <span className={`tag ${kind}`}>{label}</span>
}

function RunDetailDrawer({
  runId,
  onClose,
}: {
  runId: string
  onClose: () => void
}) {
  const [run, setRun] = useState<RunDetail | null>(null)
  const [events, setEvents] = useState<RunEvent[]>([])
  const [scores, setScores] = useState<Score[]>([])
  const [error, setError] = useState<string | null>(null)
  const [streamState, setStreamState] = useState<'connecting' | 'live' | 'reconnecting'>(
    'connecting',
  )

  useEffect(() => {
    let active = true
    void Promise.all([getRun(runId), getRunEvents(runId), getRunScores(runId)])
      .then(([nextRun, nextEvents, nextScores]) => {
        if (!active) return
        setRun(nextRun)
        setEvents(nextEvents)
        setScores(nextScores)
      })
      .catch((cause: unknown) => {
        if (active) setError(errorMessage(cause))
      })
    return () => {
      active = false
    }
  }, [runId])

  useEffect(() => {
    if (!run || run.status !== 'running') return
    const source = new EventSource(`${apiUrl(`/v1/runs/${encodeURIComponent(runId)}/stream`)}`)
    source.onopen = () => setStreamState('live')
    source.onerror = () => setStreamState('reconnecting')
    source.addEventListener('score', (event) => {
      try {
        const score = JSON.parse((event as MessageEvent<string>).data) as Score
        setRun((current) =>
          current ? { ...current, current_score: score, updated_at: score.created_at } : current,
        )
        setScores((current) =>
          [...current.filter((item) => item.id !== score.id), score].sort(
            (left, right) => left.seq - right.seq,
          ),
        )
      } catch {
        setError('The score stream returned invalid JSON.')
      }
    })
    return () => source.close()
  }, [run, runId])

  return (
    <div className="drawer-backdrop" onMouseDown={(event) => {
      if (event.target === event.currentTarget) onClose()
    }}>
      <aside className="run-drawer" role="dialog" aria-modal="true" aria-label="Run details">
        <div className="drawer-header">
          <div>
            <div className="eyebrow">RUN DETAIL</div>
            <h2>{run ? run.run_id.slice(0, 16) : 'Loading run…'}</h2>
          </div>
          <button className="icon-button" aria-label="Close run details" onClick={onClose}>
            ×
          </button>
        </div>
        {error && <div className="inline-error" role="alert">{error}</div>}
        {!run && !error ? (
          <LoadingState label="Loading stored events and scores…" />
        ) : run ? (
          <div className="drawer-content">
            <div className="drawer-status-row">
              <StatusTag status={run.status} />
              <OutcomeTag run={run} />
              {run.synthetic && <span className="tag tag-synthetic">Synthetic</span>}
            </div>
            <section className="detail-block">
              <div className="detail-label">Task</div>
              <p className="task-copy">{run.task_text}</p>
              <div className="metadata-grid">
                <MetaValue label="Framework" value={run.framework} />
                <MetaValue label="Domain" value={run.domain} />
                <MetaValue label="Mode" value={run.mode} />
                <MetaValue label="Started" value={formatTimestamp(run.created_at)} />
              </div>
            </section>

            <section className="detail-block">
              <div className="section-title-row">
                <div>
                  <div className="detail-label">MONITOR OUTPUT</div>
                  <h3>Risk timeline</h3>
                </div>
                {run.status === 'running' && (
                  <span className={`stream-indicator ${streamState}`}>
                    <i />
                    {streamState === 'live' ? 'Live stream' : streamState}
                  </span>
                )}
              </div>
              <RiskChart scores={scores} />
              {run.current_score && (
                <div className="current-score">
                  <div>
                    <span className="detail-label">Current recommendation</span>
                    <strong className={`recommendation recommendation-${run.current_score.recommendation.toLowerCase()}`}>
                      {run.current_score.recommendation.replaceAll('_', ' ')}
                    </strong>
                  </div>
                  <div>
                    <span className="detail-label">Calibrated risk</span>
                    <strong>
                      {run.current_score.calibrated_risk === null
                        ? 'Unknown'
                        : formatPercent(run.current_score.calibrated_risk)}
                    </strong>
                  </div>
                  <div>
                    <span className="detail-label">Model version</span>
                    <code>{run.current_score.model_version}</code>
                  </div>
                </div>
              )}
              {run.current_score?.reasons.length ? (
                <div className="evidence-list">
                  <span className="detail-label">Observable evidence</span>
                  {run.current_score.reasons.map((reason, index) => (
                    <div className="evidence-row" key={`${reason.code}-${index}`}>
                      <span className="evidence-symbol">↳</span>
                      <div>
                        <strong>{reason.code.replaceAll('_', ' ')}</strong>
                        <small>Event IDs: {reason.event_ids.join(', ') || 'not linked'}</small>
                      </div>
                    </div>
                  ))}
                </div>
              ) : (
                <p className="muted-note">No supported reason evidence was recorded.</p>
              )}
            </section>

            <section className="detail-block">
              <div className="section-title-row">
                <div>
                  <div className="detail-label">OBSERVATIONS</div>
                  <h3>Event timeline <span className="count-chip">{events.length}</span></h3>
                </div>
              </div>
              {events.length ? (
                <ol className="event-timeline">
                  {events.map((event) => {
                    const score = scores.find((item) => item.seq === event.seq)
                    return (
                      <li key={event.event_id} className="event-item">
                        <span className={`event-node ${event.status === 'error' ? 'error' : ''}`} />
                        <div className="event-content">
                          <div className="event-topline">
                            <strong>{event.tool_name ?? event.kind.replaceAll('_', ' ')}</strong>
                            <span>#{event.seq + 1}</span>
                          </div>
                          <span className="event-kind">{event.actor} · {event.status}</span>
                          {(event.action_text || event.observation_text) && (
                            <p>{event.action_text ?? event.observation_text}</p>
                          )}
                          {score && (
                            <div className="event-score">
                              <span>{score.recommendation.replaceAll('_', ' ')}</span>
                              <span>
                                {score.calibrated_risk === null
                                  ? 'Risk unknown'
                                  : `${formatPercent(score.calibrated_risk)} risk`}
                              </span>
                            </div>
                          )}
                        </div>
                      </li>
                    )
                  })}
                </ol>
              ) : (
                <EmptyState
                  compact
                  title="No events recorded"
                  message="This run has no persisted observable events."
                />
              )}
            </section>

            <section className="detail-block">
              <div className="section-title-row">
                <div>
                  <div className="detail-label">POLICY AUDIT</div>
                  <h3>Interventions</h3>
                </div>
              </div>
              <EmptyState
                compact
                title="No interventions recorded"
                message="The monitor is observational and does not change agent execution."
              />
            </section>

            {run.status === 'completed' && run.outcome && (
              <section className="final-outcome">
                <span className="detail-label">INDEPENDENT FINAL OUTCOME</span>
                <strong>{run.outcome.toUpperCase()}</strong>
                <small>{run.outcome_provenance ?? 'No provenance supplied'}</small>
              </section>
            )}
          </div>
        ) : null}
      </aside>
    </div>
  )
}

function MetaValue({ label, value }: { label: string; value: string }) {
  return (
    <div>
      <span>{label}</span>
      <strong>{value}</strong>
    </div>
  )
}

function RiskChart({ scores }: { scores: Score[] }) {
  const points = scores
    .map((score, index) => ({ score, index }))
    .filter(({ score }) => score.calibrated_risk !== null)
  if (!points.length) {
    return (
      <div className="chart-empty">
        <span>Risk is unknown or unavailable for the current event prefix.</span>
      </div>
    )
  }
  const width = 620
  const height = 150
  const coordinates = points.map(({ score }, index) => ({
    x: points.length === 1 ? width / 2 : (index / (points.length - 1)) * width,
    y: height - (score.calibrated_risk ?? 0) * height,
    score,
  }))
  const path = coordinates
    .map((point, index) => `${index ? 'L' : 'M'} ${point.x} ${point.y}`)
    .join(' ')
  const area = `${path} L ${width} ${height} L 0 ${height} Z`
  return (
    <div className="risk-chart">
      <svg
        role="img"
        aria-label="Calibrated failure risk by event sequence"
        viewBox={`0 0 ${width} ${height}`}
        preserveAspectRatio="none"
      >
        {[0.25, 0.5, 0.75].map((level) => {
          const y = height - level * height
          return (
            <g key={level}>
              <line x1="0" x2={width} y1={y} y2={y} className="chart-grid" />
              <text x="0" y={y - 4} className="chart-label">{level.toFixed(2)}</text>
            </g>
          )
        })}
        <path d={area} className="chart-area" />
        <path d={path} className="chart-line" />
        {coordinates.map((point) => (
          <circle
            key={point.score.id}
            cx={point.x}
            cy={point.y}
            r="3.5"
            className="chart-point"
          >
            <title>
              Event {point.score.seq + 1}: {formatPercent(point.score.calibrated_risk)}
            </title>
          </circle>
        ))}
      </svg>
      <div className="chart-axis">
        <span>Event 1</span>
        <span>Event {scores.length}</span>
      </div>
    </div>
  )
}

const replayFixtures: {
  id: string
  name: string
  description: string
  task: string
  events: RunEvent[]
}[] = [
  {
    id: 'tool-cycle',
    name: 'Tool call and observation',
    description: 'A short synthetic read-only tool interaction.',
    task: 'Synthetic fixture: inspect a local sample file.',
    events: [
      {
        event_id: 'fixture-call-1',
        seq: 0,
        kind: 'tool_call',
        actor: 'agent',
        status: 'unknown',
        tool_name: 'read_file',
        call_id: 'fixture-call-1',
        action_text: 'Read the requested sample file.',
        observation_text: null,
      },
      {
        event_id: 'fixture-result-1',
        seq: 1,
        kind: 'tool_result',
        actor: 'environment',
        status: 'ok',
        tool_name: 'read_file',
        call_id: 'fixture-call-1',
        action_text: null,
        observation_text: 'Synthetic file contents returned by the fixture.',
      },
      {
        event_id: 'fixture-message-1',
        seq: 2,
        kind: 'assistant_message',
        actor: 'assistant',
        status: 'unknown',
        tool_name: null,
        call_id: null,
        action_text: 'The synthetic inspection is complete.',
        observation_text: null,
      },
    ],
  },
  {
    id: 'tool-error',
    name: 'Observable tool error',
    description: 'A synthetic error response followed by a visible replan.',
    task: 'Synthetic fixture: demonstrate an observable tool error.',
    events: [
      {
        event_id: 'fixture-error-call',
        seq: 0,
        kind: 'tool_call',
        actor: 'agent',
        status: 'unknown',
        tool_name: 'lookup_item',
        call_id: 'fixture-error-1',
        action_text: 'Look up a synthetic item by its fixture ID.',
        observation_text: null,
      },
      {
        event_id: 'fixture-error-result',
        seq: 1,
        kind: 'tool_result',
        actor: 'environment',
        status: 'error',
        tool_name: 'lookup_item',
        call_id: 'fixture-error-1',
        action_text: null,
        observation_text: 'Synthetic fixture error: item was not found.',
      },
      {
        event_id: 'fixture-replan',
        seq: 2,
        kind: 'assistant_message',
        actor: 'assistant',
        status: 'unknown',
        tool_name: null,
        call_id: null,
        action_text: 'Replan using only information already observed.',
        observation_text: null,
      },
    ],
  },
]

type ReplayFixture = (typeof replayFixtures)[number]

function ReplayPage() {
  const [replay, setReplay] = useState<ReplayResponse | null>(null)
  const [fixture, setFixture] = useState<ReplayFixture>(replayFixtures[0])
  const [events, setEvents] = useState<RunEvent[]>([])
  const [scores, setScores] = useState<Score[]>([])
  const [seekValue, setSeekValue] = useState(0)
  const [error, setError] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  const [streamState, setStreamState] = useState<'connecting' | 'live' | 'reconnecting'>(
    'connecting',
  )

  const reload = useCallback(async (replayId: string, runId: string) => {
    const [nextReplay, nextEvents, nextScores] = await Promise.all([
      getReplay(replayId),
      getRunEvents(runId),
      getRunScores(runId),
    ])
    setReplay(nextReplay)
    setEvents(nextEvents)
    setScores(nextScores)
    setSeekValue((value) => Math.min(value, nextEvents.length))
  }, [])

  useEffect(() => {
    const replayId = replay?.replay_id
    const runId = replay?.run_id
    const status = replay?.status
    if (!replayId || !runId || !status) return
    let active = true
    const update = () => {
      void reload(replayId, runId).catch((cause: unknown) => {
        if (active) setError(errorMessage(cause))
      })
    }
    update()
    if (status === 'completed' || status === 'failed') {
      return () => {
        active = false
      }
    }
    const timer = window.setInterval(update, 500)
    return () => {
      active = false
      window.clearInterval(timer)
    }
  }, [reload, replay?.replay_id, replay?.run_id, replay?.status])

  useEffect(() => {
    const runId = replay?.run_id
    const status = replay?.status
    if (!runId || status === 'completed') return
    const source = new EventSource(
      apiUrl(`/v1/runs/${encodeURIComponent(runId)}/stream`),
    )
    source.onopen = () => setStreamState('live')
    source.onerror = () => setStreamState('reconnecting')
    source.addEventListener('score', (event) => {
      try {
        const score = JSON.parse((event as MessageEvent<string>).data) as Score
        setScores((current) =>
          [...current.filter((item) => item.id !== score.id), score].sort(
            (left, right) => left.seq - right.seq,
          ),
        )
      } catch {
        setError('The score stream returned invalid JSON.')
      }
    })
    return () => source.close()
  }, [replay?.run_id, replay?.status])

  const start = async () => {
    setBusy(true)
    setError(null)
    try {
      const created = await createReplay(fixture.task, fixture.events)
      setEvents([])
      setScores([])
      setReplay({
        ...created,
        cursor: 0,
        total_events: fixture.events.length,
        speed: 1,
        updated_at: new Date().toISOString(),
      })
    } catch (cause) {
      setError(errorMessage(cause))
    } finally {
      setBusy(false)
    }
  }

  const control = async (
    action: 'pause' | 'resume' | 'step' | 'seek' | 'speed',
    value?: number,
  ) => {
    if (!replay) return
    setBusy(true)
    setError(null)
    try {
      const updated = await controlReplay(replay.replay_id, action, value)
      setReplay(updated)
      if (action === 'seek' && value !== undefined) setSeekValue(value)
    } catch (cause) {
      setError(errorMessage(cause))
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="replay-layout">
      <section className="panel replay-setup">
        <div className="panel-heading">
          <div>
            <div className="eyebrow">SYNTHETIC FIXTURES</div>
            <h2>Choose a trace</h2>
          </div>
          <span className="tag tag-synthetic">Synthetic only</span>
        </div>
        <p className="panel-description">
          These fixtures contain visible event text only. No shell, tool, or
          external command is executed, and no outcome label is supplied.
        </p>
        <div className="fixture-list">
          {replayFixtures.map((item) => (
            <button
              key={item.id}
              className={`fixture-option ${fixture.id === item.id ? 'is-selected' : ''}`}
              type="button"
              aria-pressed={fixture.id === item.id}
              onClick={() => setFixture(item)}
              disabled={busy || (replay !== null && replay.status !== 'completed')}
            >
              <span className="fixture-icon">{item.id === 'tool-cycle' ? '↗' : '⚠'}</span>
              <span>
                <strong>{item.name}</strong>
                <small>{item.description}</small>
              </span>
              {fixture.id === item.id && <span className="selected-check">✓</span>}
            </button>
          ))}
        </div>
        <button className="primary-button start-replay" type="button" disabled={busy || (replay !== null && replay.status !== 'completed')} onClick={() => void start()}>
          <span aria-hidden="true">▷</span>
          {busy ? 'Working…' : 'Start synthetic replay'}
        </button>
        {replay?.status === 'completed' && (
          <button
            className="secondary-button new-replay-button"
            type="button"
            onClick={() => {
              setReplay(null)
              setEvents([])
              setScores([])
              setError(null)
            }}
          >
            Start another fixture
          </button>
        )}
      </section>

      <section className="panel replay-stage">
        <div className="panel-heading">
          <div>
            <div className="eyebrow">REPLAY CONTROL</div>
            <h2>{replay ? fixture.name : 'No active replay'}</h2>
          </div>
          {replay && <span className="tag tag-running"><i />{replay.status}</span>}
        </div>
        {error && <div className="inline-error" role="alert">{error}</div>}
        {!replay ? (
          <EmptyState
            title="Ready for a synthetic trace"
            message="Start a fixture to see its event sequence and persisted monitor scores."
          />
        ) : (
          <>
            <div className="replay-identity">
              <span className="replay-id-chip">RUN {replay.run_id.slice(0, 12)}</span>
              <span className={`stream-indicator ${streamState}`}><i />{streamState}</span>
            </div>
            <div className="replay-progress">
              <div className="progress-caption">
                <span>Event cursor</span>
                <strong>{replay.cursor} <small>/ {replay.total_events}</small></strong>
              </div>
              <input
                aria-label="Seek replay cursor"
                type="range"
                min={0}
                max={Math.max(0, events.length)}
                value={Math.min(seekValue, events.length)}
                onChange={(event) => setSeekValue(Number(event.target.value))}
              />
              <button
                className="secondary-button seek-button"
                type="button"
                disabled={busy || seekValue === replay.cursor}
                onClick={() => void control('seek', seekValue)}
              >
                Seek to event {seekValue}
              </button>
            </div>
            <div className="replay-controls">
              <div className="control-buttons">
                <button
                  className="secondary-button"
                  type="button"
                  disabled={busy || replay.status !== 'running'}
                  onClick={() => void control('pause')}
                >
                  Pause
                </button>
                <button
                  className="secondary-button"
                  type="button"
                  disabled={busy || replay.status !== 'paused'}
                  onClick={() => void control('resume')}
                >
                  Resume
                </button>
                <button
                  className="primary-button compact-button"
                  type="button"
                  disabled={busy || replay.status === 'completed' || replay.cursor >= replay.total_events}
                  onClick={() => void control('step')}
                >
                  Step one event
                </button>
              </div>
              <label className="speed-select">
                <span>Playback speed</span>
                <select
                  aria-label="Replay speed"
                  value={replay.speed}
                  disabled={busy || replay.status === 'completed'}
                  onChange={(event) => void control('speed', Number(event.target.value))}
                >
                  <option value={0.5}>0.5×</option>
                  <option value={1}>1×</option>
                  <option value={2}>2×</option>
                  <option value={5}>5×</option>
                </select>
              </label>
            </div>
            <div className="replay-feed">
              {events.length ? (
                events.map((event) => {
                  const score = scores.find((item) => item.seq === event.seq)
                  return (
                    <div className="replay-event" key={event.event_id}>
                      <div className={`replay-event-index ${event.status === 'error' ? 'error' : ''}`}>
                        {String(event.seq + 1).padStart(2, '0')}
                      </div>
                      <div className="replay-event-body">
                        <div className="replay-event-heading">
                          <strong>{event.tool_name ?? event.kind.replaceAll('_', ' ')}</strong>
                          <span className={`tag ${event.status === 'error' ? 'tag-failure' : 'tag-neutral'}`}>
                            {event.status}
                          </span>
                        </div>
                        <p>{event.action_text ?? event.observation_text ?? 'No text content'}</p>
                        {score && (
                          <div className="replay-score-row">
                            <span>{score.recommendation.replaceAll('_', ' ')}</span>
                            <span>
                              {score.calibrated_risk === null
                                ? 'Unknown risk'
                                : `${formatPercent(score.calibrated_risk)} risk`}
                            </span>
                            <span>{score.model_version}</span>
                          </div>
                        )}
                      </div>
                    </div>
                  )
                })
              ) : (
                <EmptyState
                  compact
                  title="Waiting for the first event"
                  message="The replay worker will persist each fixture event before scoring it."
                />
              )}
            </div>
            <div className="replay-note">
              <span className="note-dot" />
              Fixture only · no terminal outcome · no automatic agent action
            </div>
          </>
        )}
      </section>
    </div>
  )
}

function ExperimentsPage() {
  const [report, setReport] = useState<TemporalReport | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)
  useEffect(() => {
    let active = true
    void getTemporalReport()
      .then((result) => {
        if (active) setReport(result)
      })
      .catch((cause: unknown) => {
        if (active) setError(errorMessage(cause))
      })
      .finally(() => {
        if (active) setLoading(false)
      })
    return () => {
      active = false
    }
  }, [])

  if (loading) return <LoadingState label="Verifying the report manifest…" />
  if (error) return <div className="inline-error" role="alert">{error}</div>
  if (!report?.available) {
    return (
      <section className="panel reports-empty">
        <EmptyState
          title="No verified evaluation report available"
          message={report?.reason ?? 'Generate a temporal evaluation report to populate this view.'}
        />
      </section>
    )
  }

  return (
    <div className="report-page">
      <div className="report-warning">
        <span className="warning-icon">!</span>
        <div>
          <strong>Exploratory results · not benchmark evidence</strong>
          <p>
            These values come from the checksummed temporal report. The held-out
            sample has only {report.test?.group_count ?? 0} independent repository
            groups, so estimates are highly uncertain.
          </p>
        </div>
      </div>
      <section className="report-summary-grid">
        <MetricCard
          label="Held-out traces"
          value={String(report.test?.trace_count ?? '—')}
          detail={`${report.test?.group_count ?? 0} independent repository groups`}
          icon="⌂"
          accent="blue"
        />
        <MetricCard
          label="Labeled prefixes"
          value={(report.test?.nonterminal_labeled_prefixes ?? 0).toLocaleString()}
          detail="Nonterminal test prefixes"
          icon="≋"
          accent="violet"
        />
        <MetricCard
          label="Primary metric"
          value="AUPRC"
          detail={report.primary_metric ?? 'Metric definition unavailable'}
          icon="↗"
          accent="green"
        />
      </section>
      <section className="panel report-models">
        <div className="panel-heading">
          <div>
            <div className="eyebrow">HELD-OUT TEST</div>
            <h2>Temporal model comparison</h2>
          </div>
          <span className="panel-caption">Run-weighted nonterminal prefixes</span>
        </div>
        <div className="table-scroll">
          <table className="run-table evaluation-table">
            <thead>
              <tr>
                <th>Model</th>
                <th>AUPRC</th>
                <th>AUROC</th>
                <th>Brier</th>
                <th>Recall</th>
                <th>AP 95% repository interval</th>
                <th>Runs / groups</th>
              </tr>
            </thead>
            <tbody>
              {report.models?.map((model) => {
                const interval = model.test.repository_bootstrap_95_ci?.intervals?.average_precision
                return (
                  <tr key={model.name}>
                    <td><strong className="model-name">{model.name.replaceAll('_', ' ')}</strong></td>
                    <td>{model.test.average_precision.toFixed(4)}</td>
                    <td>{model.test.roc_auc.toFixed(4)}</td>
                    <td>{model.test.brier_score.toFixed(4)}</td>
                    <td>{formatPercent(model.test.recall)}</td>
                    <td>
                      {interval
                        ? `${interval[0].toFixed(4)}–${interval[1].toFixed(4)}`
                        : 'Not reported'}
                    </td>
                    <td>{model.test.trace_count} / {model.test.group_count}</td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
        <div className="report-footnote">
          Source SHA-256 <code>{report.report_sha256}</code>
        </div>
      </section>
      <section className="panel limitations-panel">
        <div className="panel-heading">
          <div>
            <div className="eyebrow">READ BEFORE INTERPRETING</div>
            <h2>Limitations</h2>
          </div>
        </div>
        <ul className="limitation-list">
          {(report.limitations ?? []).map((limitation) => (
            <li key={limitation}><span>↳</span>{limitation}</li>
          ))}
          <li><span>↳</span>The current public sample is observation-only, not a complete action-observation benchmark.</li>
        </ul>
      </section>
    </div>
  )
}

function SandboxPage() {
  const [experiments, setExperiments] = useState<StoredSandboxExperiment[]>([])
  const [runs, setRuns] = useState('100')
  const [seed, setSeed] = useState('42')
  const [faultRate, setFaultRate] = useState('0.3')
  const [loadingHistory, setLoadingHistory] = useState(true)
  const [running, setRunning] = useState(false)
  const [historyError, setHistoryError] = useState<string | null>(null)
  const [experimentError, setExperimentError] = useState<string | null>(null)

  useEffect(() => {
    let active = true
    void getSandboxExperiments(1)
      .then(({ items }) => {
        if (active) setExperiments(items)
      })
      .catch((error: unknown) => {
        if (active) setHistoryError(errorMessage(error))
      })
      .finally(() => {
        if (active) setLoadingHistory(false)
      })
    return () => {
      active = false
    }
  }, [])

  const submitExperiment = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault()
    const taskCount = Number(runs)
    const taskSeed = Number(seed)
    const injectedFaultRate = Number(faultRate)
    if (!Number.isInteger(taskCount) || taskCount < 1 || taskCount > 200) {
      setExperimentError('Choose between 1 and 200 tasks.')
      return
    }
    if (!Number.isInteger(taskSeed) || taskSeed < 0 || taskSeed > 2_147_483_647) {
      setExperimentError('Seed must be an integer between 0 and 2147483647.')
      return
    }
    if (!Number.isFinite(injectedFaultRate) || injectedFaultRate < 0 || injectedFaultRate > 1) {
      setExperimentError('Fault rate must be between 0 and 1.')
      return
    }

    setRunning(true)
    setExperimentError(null)
    try {
      const experiment = await createSandboxExperiment({
        runs: taskCount,
        seed: taskSeed,
        fault_rate: injectedFaultRate,
      })
      setHistoryError(null)
      setExperiments((current) => [
        experiment,
        ...current.filter((item) => item.experiment_id !== experiment.experiment_id),
      ])
    } catch (error) {
      setExperimentError(errorMessage(error))
    } finally {
      setRunning(false)
    }
  }

  const latest = experiments[0]
  return (
    <div className="sandbox-page">
      <section className="panel sandbox-control-panel">
        <div className="panel-heading">
          <div>
            <div className="eyebrow">PHASE 8 · SYNTHETIC ONLY</div>
            <h2>Paired recovery experiment</h2>
            <p className="panel-description">
              Compare control, shadow, and bounded heuristic policies on identical
              seeded tasks. The learned arm runs only when this API has a loaded
              model; abstentions and OOD scores never authorize recovery.
            </p>
          </div>
          <span className="sandbox-synthetic-badge">NO REAL TOOLS</span>
        </div>

        <form className="sandbox-form" onSubmit={(event) => void submitExperiment(event)}>
          <label>
            Task count
            <input
              aria-label="Task count"
              type="number"
              min="1"
              max="200"
              step="1"
              required
              value={runs}
              onChange={(event) => setRuns(event.target.value)}
            />
          </label>
          <label>
            Seed
            <input
              aria-label="Experiment seed"
              type="number"
              min="0"
              max="2147483647"
              step="1"
              required
              value={seed}
              onChange={(event) => setSeed(event.target.value)}
            />
          </label>
          <label>
            Injected transient-fault rate
            <select
              aria-label="Fault rate"
              value={faultRate}
              onChange={(event) => setFaultRate(event.target.value)}
            >
              <option value="0">0%</option>
              <option value="0.1">10%</option>
              <option value="0.3">30%</option>
              <option value="0.5">50%</option>
              <option value="1">100%</option>
            </select>
          </label>
          <button
            className="primary-button sandbox-run-button"
            type="submit"
            disabled={running || loadingHistory}
          >
            {running ? 'Running synthetic experiment…' : 'Run paired experiment'}
          </button>
        </form>

        <div className="sandbox-guardrails">
          <span><i /> No external tool execution</span>
          <span><i /> Writes are never retried</span>
          <span><i /> Max 200 tasks · 20 steps each</span>
        </div>
        {historyError && (
          <p className="sandbox-inline-error" role="alert">
            Could not load saved experiments: {historyError}
          </p>
        )}
        {experimentError && (
          <p className="sandbox-inline-error" role="alert">
            Could not run experiment: {experimentError}
          </p>
        )}
      </section>

      <section className="panel sandbox-results-panel" aria-live="polite">
        <div className="panel-heading">
          <div>
            <div className="eyebrow">INDEPENDENT FINAL-STATE CHECKS</div>
            <h2>Latest experiment</h2>
          </div>
          {latest && (
            <span className="sandbox-experiment-id">
              {formatTimestamp(latest.created_at)}
            </span>
          )}
        </div>
        {loadingHistory ? (
          <LoadingState label="Loading saved sandbox experiments…" />
        ) : latest ? (
          <SandboxExperimentResults experiment={latest} />
        ) : (
          <EmptyState
            title="No sandbox experiments saved"
            message="Run a synthetic paired experiment to see its independently checked results here."
          />
        )}
      </section>
    </div>
  )
}

function SandboxExperimentResults({
  experiment,
}: {
  experiment: StoredSandboxExperiment
}) {
  const report: SandboxExperimentReport = experiment.result
  const arms = Object.entries(report.arm_summaries)
  const comparisons = Object.entries(report.paired_comparisons_vs_control)
  return (
    <>
      <div className="sandbox-report-meta">
        <span>{report.task_count} paired tasks</span>
        <span>Seed {report.seed}</span>
        <span>{formatPercent(report.fault_rate)} injected faults</span>
        <span className="tag-synthetic">SYNTHETIC ONLY</span>
      </div>
      <div className="table-scroll">
        <table className="run-table sandbox-results-table">
          <thead>
            <tr>
              <th scope="col">Arm</th>
              <th scope="col">Success</th>
              <th scope="col">Interventions / task</th>
              <th scope="col">False stops</th>
              <th scope="col">Learned model signals</th>
            </tr>
          </thead>
          <tbody>
            {arms.map(([name, summary]) => (
              <tr key={name}>
                <td>{name}</td>
                <td>
                  {summary.status === 'evaluated'
                    ? `${summary.successes ?? 0}/${summary.episodes ?? 0} · ${formatPercent(summary.success_rate ?? null)}`
                    : 'Unavailable'}
                  {summary.status === 'unavailable' && summary.reason && (
                    <small className="sandbox-unavailable-reason">{summary.reason}</small>
                  )}
                </td>
                <td>
                  {summary.status === 'evaluated'
                    ? (summary.interventions_per_episode ?? 0).toFixed(2)
                    : '—'}
                </td>
                <td>{summary.status === 'evaluated' ? summary.false_stops ?? 0 : '—'}</td>
                <td>
                  {name === 'learned' && summary.status === 'evaluated'
                    ? `${summary.model_versions?.join(', ') || 'Loaded model'} · ${summary.model_score_steps ?? 0} usable · ${summary.model_abstentions ?? 0} abstain · ${summary.model_ood_steps ?? 0} OOD`
                    : '—'}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {comparisons.length > 0 && (
        <div className="sandbox-comparisons">
          <h3>Paired difference versus control</h3>
          <div className="sandbox-comparison-grid">
            {comparisons.map(([name, comparison]) => (
              <article className="sandbox-comparison-card" key={name}>
                <span>{name}</span>
                <strong>
                  {comparison.paired_success_difference > 0 ? '+' : ''}
                  {(comparison.paired_success_difference * 100).toFixed(1)} pp
                </strong>
                <small>
                  95% paired bootstrap CI: [
                  {(comparison.paired_bootstrap_95_ci[0] * 100).toFixed(1)},
                  {' '}{(comparison.paired_bootstrap_95_ci[1] * 100).toFixed(1)}] pp
                </small>
                <small>
                  Recovered {comparison.recovered_control_failures}/
                  {comparison.control_failures} control failures · harmed{' '}
                  {comparison.harmed_control_successes} control successes
                </small>
              </article>
            ))}
          </div>
        </div>
      )}
      <ul className="sandbox-limitations">
        {report.limitations.map((limitation) => <li key={limitation}>{limitation}</li>)}
      </ul>
    </>
  )
}

function LoadingState({ label }: { label: string }) {
  return (
    <div className="loading-state" role="status">
      <span className="loading-spinner" />
      <span>{label}</span>
    </div>
  )
}

function EmptyState({
  title,
  message,
  compact = false,
}: {
  title: string
  message: string
  compact?: boolean
}) {
  return (
    <div className={`empty-state ${compact ? 'compact' : ''}`}>
      <span className="empty-glyph" aria-hidden="true">⌁</span>
      <strong>{title}</strong>
      <p>{message}</p>
    </div>
  )
}

export default App
