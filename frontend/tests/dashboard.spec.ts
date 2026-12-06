import { expect, test, type Page } from '@playwright/test'
import type {
  DashboardSummary,
  ModelsResponse,
  ReplayResponse,
  RunDetail,
  RunEvent,
  RunSummary,
  StoredSandboxExperiment,
  Score,
  TemporalReport,
} from '../src/types'

const timestamp = '2026-01-02T03:04:05Z'

const summary: DashboardSummary = {
  total_runs: 1,
  labeled_runs: 1,
  successful_runs: 0,
  failed_runs: 1,
  success_rate: 0,
  scored_runs: 1,
  alerting_runs: 1,
  alert_rate: 1,
  score_count: 2,
  unavailable_scores: 0,
  domains: ['support'],
  median_latency_ms: 12.5,
  p95_latency_ms: 18.2,
  model_versions: [{ model_version: 'baseline-v1', run_count: 1 }],
}

const sampleRun: RunSummary = {
  run_id: 'trace-001',
  framework: 'test-agent',
  domain: 'support',
  mode: 'observe',
  schema_version: '1',
  status: 'completed',
  synthetic: false,
  created_at: timestamp,
  updated_at: timestamp,
  outcome: 'failure',
}

const sampleScore: Score = {
  id: 1,
  run_id: sampleRun.run_id,
  seq: 0,
  model_version: 'baseline-v1',
  feature_version: 'features-v1',
  calibrated_risk: 0.62,
  uncertainty: 0.1,
  ood: false,
  status: 'ok',
  recommendation: 'WARN',
  reasons: [{ code: 'repeated_tool_error', event_ids: ['event-001'] }],
  latency_ms: 12.5,
  created_at: timestamp,
}

const sampleDetail: RunDetail = {
  ...sampleRun,
  task_text: 'Inspect a synthetic task',
  outcome_provenance: 'independent evaluator',
  current_score: sampleScore,
}

const sampleEvents: RunEvent[] = [
  {
    event_id: 'event-001',
    seq: 0,
    kind: 'tool_result',
    actor: 'environment',
    status: 'error',
    tool_name: 'read_file',
    call_id: 'call-001',
    action_text: null,
    observation_text: 'The synthetic file was unavailable.',
  },
]

const modelResponse: ModelsResponse = {
  loaded: [{ model_version: 'baseline-v1', feature_version: 'features-v1' }],
  status: 'ready',
}

const emptySummary: DashboardSummary = {
  ...summary,
  total_runs: 0,
  labeled_runs: 0,
  successful_runs: 0,
  failed_runs: 0,
  success_rate: null,
  scored_runs: 0,
  alerting_runs: 0,
  alert_rate: null,
  score_count: 0,
  unavailable_scores: 0,
  domains: [],
  median_latency_ms: null,
  p95_latency_ms: null,
  model_versions: [],
}

const exploratoryReport: TemporalReport = {
  available: true,
  report_id: 'temporal-evaluation-v1',
  report_sha256: 'a'.repeat(64),
  primary_metric: 'Run-weighted average precision',
  test: {
    trace_count: 50,
    group_count: 7,
    nonterminal_labeled_prefixes: 1452,
  },
  models: [
    {
      name: 'logistic_regression',
      validation_average_precision: 0.9,
      test: {
        average_precision: 0.9557,
        roc_auc: 0.8483,
        brier_score: 0.1328,
        f1: 0.8,
        precision: 0.9,
        recall: 0.72,
        prefix_count: 1452,
        trace_count: 50,
        group_count: 7,
        repository_bootstrap_95_ci: { intervals: { average_precision: [0.6018, 0.9816] } },
      },
    },
  ],
  limitations: ['Only seven independent repository groups are available.'],
}

const sandboxExperiment: StoredSandboxExperiment = {
  experiment_id: 'sandbox-exp-001',
  created_at: timestamp,
  result: {
    schema_version: 'agentguard.sandbox.experiment.v1',
    synthetic: true,
    seed: 42,
    task_count: 5,
    fault_rate: 0.3,
    arm_summaries: {
      control: {
        status: 'evaluated',
        episodes: 5,
        successes: 3,
        success_rate: 0.6,
        interventions: 0,
        interventions_per_episode: 0,
        false_stops: 0,
      },
      shadow: {
        status: 'evaluated',
        episodes: 5,
        successes: 3,
        success_rate: 0.6,
        interventions: 0,
        interventions_per_episode: 0,
        false_stops: 0,
      },
      heuristic: {
        status: 'evaluated',
        episodes: 5,
        successes: 4,
        success_rate: 0.8,
        interventions: 2,
        interventions_per_episode: 0.4,
        false_stops: 0,
      },
      learned: {
        status: 'unavailable',
        reason: 'No verified runtime scorer was supplied.',
      },
    },
    paired_comparisons_vs_control: {
      shadow: {
        paired_episodes: 5,
        paired_success_difference: 0,
        paired_bootstrap_95_ci: [0, 0],
        recovered_control_failures: 0,
        control_failures: 2,
        recovery_rate_among_control_failures: 0,
        harmed_control_successes: 0,
      },
      heuristic: {
        paired_episodes: 5,
        paired_success_difference: 0.2,
        paired_bootstrap_95_ci: [0, 0.4],
        recovered_control_failures: 1,
        control_failures: 2,
        recovery_rate_among_control_failures: 0.5,
        harmed_control_successes: 0,
      },
    },
    limitations: ['Synthetic scripted-agent results are not public-data evidence.'],
  },
}

const learnedSandboxExperiment: StoredSandboxExperiment = {
  ...sandboxExperiment,
  experiment_id: 'sandbox-exp-model-001',
  result: {
    ...sandboxExperiment.result,
    arm_summaries: {
      ...sandboxExperiment.result.arm_summaries,
      learned: {
        status: 'evaluated',
        episodes: 5,
        successes: 3,
        success_rate: 0.6,
        interventions: 1,
        interventions_per_episode: 0.2,
        false_stops: 0,
        model_score_steps: 7,
        model_abstentions: 4,
        model_ood_steps: 2,
        model_versions: ['baseline@v1'],
      },
    },
    paired_comparisons_vs_control: {
      ...sandboxExperiment.result.paired_comparisons_vs_control,
      learned: {
        paired_episodes: 5,
        paired_success_difference: 0,
        paired_bootstrap_95_ci: [-0.2, 0.2],
        recovered_control_failures: 0,
        control_failures: 2,
        recovery_rate_among_control_failures: 0,
        harmed_control_successes: 0,
      },
    },
  },
}

interface ApiOptions {
  summary?: DashboardSummary
  runs?: RunSummary[]
  detail?: RunDetail
  events?: RunEvent[]
  scores?: Score[]
  models?: ModelsResponse
  report?: TemporalReport
  failSummary?: boolean
}

async function installApi(page: Page, options: ApiOptions = {}) {
  const {
    summary: currentSummary = summary,
    runs = [sampleRun],
    detail = sampleDetail,
    events = sampleEvents,
    scores = [sampleScore],
    models = modelResponse,
    report = { available: false, reason: 'No report file is present.' },
    failSummary = false,
  } = options

  await page.route('**/v1/**', async (route) => {
    const url = new URL(route.request().url())
    const path = url.pathname
    if (path === '/v1/metrics/summary') {
      if (failSummary) {
        await route.fulfill({ status: 503, json: { detail: 'summary unavailable' } })
      } else {
        await route.fulfill({ json: currentSummary })
      }
    } else if (path === '/v1/runs') {
      await route.fulfill({ json: { items: runs, limit: 10, offset: 0 } })
    } else if (path === '/v1/models') {
      await route.fulfill({ json: models })
    } else if (path === '/v1/reports/temporal') {
      await route.fulfill({ json: report })
    } else if (path === '/v1/experiments' && route.request().method() === 'GET') {
      await route.fulfill({ json: { items: [] } })
    } else if (path === `/v1/runs/${detail.run_id}`) {
      await route.fulfill({ json: detail })
    } else if (path === `/v1/runs/${detail.run_id}/events`) {
      await route.fulfill({ json: { items: events } })
    } else if (path === `/v1/runs/${detail.run_id}/scores`) {
      await route.fulfill({ json: { items: scores } })
    } else if (path.endsWith('/stream')) {
      await route.fulfill({ status: 200, contentType: 'text/event-stream', body: '' })
    } else {
      await route.fulfill({ status: 404, json: { detail: `Unexpected API path: ${path}` } })
    }
  })
}

test('overview metrics open the persisted run timeline and independent outcome', async ({ page }) => {
  await installApi(page)
  await page.goto('/')

  await expect(page.getByRole('heading', { name: 'Runtime overview' })).toBeVisible()
  await expect(page.getByText('0.0%', { exact: true })).toBeVisible()
  await expect(page.getByText('0 / 1 finalized runs')).toBeVisible()

  await page.getByRole('navigation', { name: 'Workspace' }).getByRole('button', { name: /Run explorer/ }).click()
  await page.getByRole('button', { name: 'Open run trace-001' }).click()

  const dialog = page.getByRole('dialog', { name: 'Run details' })
  await expect(dialog.getByText('Inspect a synthetic task')).toBeVisible()
  await expect(dialog.getByRole('heading', { name: 'Risk timeline' })).toBeVisible()
  await expect(dialog.getByRole('img', { name: 'Calibrated failure risk by event sequence' })).toBeVisible()
  await expect(dialog.locator('.current-score .recommendation')).toHaveText('WARN')
  await expect(dialog.getByText('The synthetic file was unavailable.')).toBeVisible()
  await expect(dialog.getByText('FAILURE', { exact: true })).toBeVisible()
  await expect(dialog.getByText('independent evaluator')).toBeVisible()
})

test('run search sends the query and displays an honest empty state', async ({ page }) => {
  let observedSearch = ''
  await page.route('**/v1/**', async (route) => {
    const url = new URL(route.request().url())
    if (url.pathname === '/v1/metrics/summary') {
      await route.fulfill({ json: summary })
    } else if (url.pathname === '/v1/runs') {
      observedSearch = url.searchParams.get('search') ?? ''
      await route.fulfill({
        json: { items: observedSearch ? [] : [sampleRun], limit: 10, offset: 0 },
      })
    } else if (url.pathname === '/v1/models') {
      await route.fulfill({ json: modelResponse })
    } else {
      await route.fulfill({ status: 404, json: { detail: 'Not found' } })
    }
  })
  await page.goto('/')
  await page.getByRole('navigation', { name: 'Workspace' }).getByRole('button', { name: /Run explorer/ }).click()
  await page.getByRole('textbox', { name: 'Search runs' }).fill('missing task')
  await expect(page.getByText('No runs match this view')).toBeVisible()
  expect(observedSearch).toBe('missing task')
})

test('shows a verified exploratory report with small-sample limitations', async ({ page }) => {
  await installApi(page, { summary: emptySummary, runs: [], report: exploratoryReport })
  await page.goto('/')
  await page.getByRole('button', { name: 'Evaluation reports' }).click()

  await expect(page.getByText('Exploratory results · not benchmark evidence')).toBeVisible()
  await expect(page.getByText('7 independent repository groups', { exact: true })).toBeVisible()
  await expect(page.getByText('0.9557')).toBeVisible()
  await expect(page.getByText('0.6018–0.9816')).toBeVisible()
  await expect(page.getByText('Only seven independent repository groups are available.')).toBeVisible()
})

test('shows explicit empty and API failure states without substitute metrics', async ({ page }) => {
  await installApi(page, { summary: emptySummary, runs: [] })
  await page.goto('/')
  await expect(page.getByText('No finalized outcomes in this window')).toBeVisible()
  await page.getByRole('button', { name: 'Evaluation reports' }).click()
  await expect(page.getByText('No verified evaluation report available')).toBeVisible()

  await page.unrouteAll()
  await installApi(page, { failSummary: true })
  await page.reload()
  await expect(page.getByRole('alert')).toContainText('Could not load live dashboard data')
  await expect(page.getByRole('alert')).toContainText('AgentGuard API 503')
})

test('synthetic replay supports pause, single-step, seek, and speed controls', async ({ page }) => {
  let cursor = 0
  let status: ReplayResponse['status'] = 'running'
  let speed = 1
  let fixtureEvents: RunEvent[] = []
  await page.route('**/v1/**', async (route) => {
    const url = new URL(route.request().url())
    const path = url.pathname
    if (path === '/v1/metrics/summary') {
      await route.fulfill({ json: emptySummary })
    } else if (path === '/v1/runs') {
      await route.fulfill({ json: { items: [], limit: 10, offset: 0 } })
    } else if (path === '/v1/models') {
      await route.fulfill({ json: { loaded: [], status: 'unavailable' } })
    } else if (path === '/v1/replays' && route.request().method() === 'POST') {
      fixtureEvents = route.request().postDataJSON().events as RunEvent[]
      cursor = 0
      status = 'running'
      await route.fulfill({
        json: {
          replay_id: 'replay-001',
          run_id: 'trace-replay-001',
          status: 'running',
          synthetic: true,
        },
      })
    } else if (path === '/v1/replays/replay-001') {
      await route.fulfill({
        json: {
          replay_id: 'replay-001',
          run_id: 'trace-replay-001',
          status,
          cursor,
          total_events: fixtureEvents.length,
          speed,
          synthetic: true,
          updated_at: timestamp,
        } satisfies ReplayResponse,
      })
    } else if (path === '/v1/replays/replay-001/control') {
      const body = route.request().postDataJSON() as { action: string; cursor?: number; speed?: number }
      if (body.action === 'pause') status = 'paused'
      if (body.action === 'resume') status = 'running'
      if (body.action === 'step') {
        cursor = Math.min(cursor + 1, fixtureEvents.length)
        status = 'paused'
      }
      if (body.action === 'seek' && body.cursor !== undefined) cursor = body.cursor
      if (body.action === 'speed' && body.speed !== undefined) speed = body.speed
      await route.fulfill({
        json: {
          replay_id: 'replay-001',
          run_id: 'trace-replay-001',
          status,
          cursor,
          total_events: fixtureEvents.length,
          speed,
          synthetic: true,
          updated_at: timestamp,
        } satisfies ReplayResponse,
      })
    } else if (path === '/v1/runs/trace-replay-001/events') {
      await route.fulfill({ json: { items: fixtureEvents.slice(0, cursor) } })
    } else if (path === '/v1/runs/trace-replay-001/scores') {
      await route.fulfill({ json: { items: [] } })
    } else if (path.endsWith('/stream')) {
      await route.fulfill({ status: 200, contentType: 'text/event-stream', body: '' })
    } else {
      await route.fulfill({ status: 404, json: { detail: `Unexpected API path: ${path}` } })
    }
  })

  await page.goto('/')
  await page.getByRole('button', { name: 'Replay lab' }).click()
  await page.getByRole('button', { name: 'Start synthetic replay' }).click()
  await page.getByRole('button', { name: 'Pause', exact: true }).click()
  await page.getByRole('button', { name: 'Step one event' }).click()
  await expect(page.getByText('Read the requested sample file.')).toBeVisible()
  await expect(page.locator('.progress-caption strong')).toContainText('1')

  await page.getByLabel('Replay speed').selectOption('2')
  const seek = page.getByLabel('Seek replay cursor')
  await seek.press('Home')
  await expect(seek).toHaveValue('0')
  await page.getByRole('button', { name: 'Seek to event 0' }).click()
  await expect(page.getByText('Event cursor')).toBeVisible()
  await page.getByRole('button', { name: 'Resume', exact: true }).click()
  await expect(page.getByText('running', { exact: true })).toBeVisible()
  await expect(page.getByText('Synthetic only')).toBeVisible()
})

test('sandbox lab runs a bounded synthetic experiment and labels the result', async ({ page }) => {
  let submitted: unknown
  await installApi(page)
  await page.route('**/v1/experiments/sandbox', async (route) => {
    submitted = route.request().postDataJSON()
    await route.fulfill({ status: 201, json: sandboxExperiment })
  })

  await page.goto('/')
  await page.getByRole('button', { name: 'Sandbox lab' }).click()
  await expect(page.getByRole('heading', { name: 'Paired recovery experiment' })).toBeVisible()
  await page.getByRole('spinbutton', { name: 'Task count' }).fill('5')
  await page.getByRole('spinbutton', { name: 'Experiment seed' }).fill('42')
  await page.getByLabel('Fault rate').selectOption('0.5')
  await page.getByRole('button', { name: 'Run paired experiment' }).click()

  await expect(page.getByText('4/5 · 80.0%')).toBeVisible()
  await expect(page.getByText('+20.0 pp')).toBeVisible()
  await expect(page.getByText('No verified runtime scorer was supplied.')).toBeVisible()
  await expect(page.getByText('SYNTHETIC ONLY', { exact: true })).toBeVisible()
  expect(submitted).toEqual({ runs: 5, seed: 42, fault_rate: 0.5 })
})

test('sandbox lab reports learned-model scores and abstentions when a model is loaded', async ({ page }) => {
  await installApi(page)
  await page.route('**/v1/experiments/sandbox', async (route) => {
    await route.fulfill({ status: 201, json: learnedSandboxExperiment })
  })

  await page.goto('/')
  await page.getByRole('button', { name: 'Sandbox lab' }).click()
  await page.getByRole('button', { name: 'Run paired experiment' }).click()

  await expect(page.getByText('baseline@v1 · 7 usable · 4 abstain · 2 OOD')).toBeVisible()
})

test('mobile layout keeps navigation and dashboard content within the viewport', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 })
  await installApi(page, { report: exploratoryReport })
  await page.goto('/')
  await expect(page.getByRole('heading', { name: 'Runtime overview' })).toBeVisible()
  await expect(page.getByRole('button', { name: 'Run explorer', exact: true })).toBeVisible()
  const assertNoHorizontalOverflow = async () => {
    const dimensions = await page.evaluate(() => ({
      viewport: document.documentElement.clientWidth,
      content: document.documentElement.scrollWidth,
    }))
    expect(dimensions.content).toBeLessThanOrEqual(dimensions.viewport)
  }
  await assertNoHorizontalOverflow()

  await page.getByRole('button', { name: 'Evaluation reports' }).click()
  await expect(page.getByText('Exploratory results · not benchmark evidence')).toBeVisible()
  await assertNoHorizontalOverflow()

  await page.getByRole('button', { name: 'Sandbox lab' }).click()
  await expect(page.getByRole('heading', { name: 'Paired recovery experiment' })).toBeVisible()
  await assertNoHorizontalOverflow()
})
