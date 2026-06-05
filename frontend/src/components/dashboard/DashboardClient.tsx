'use client'
import { useState } from 'react'
import BatchUploader from './BatchUploader'
import ProgressBar from './ProgressBar'
import ResultGallery from './ResultGallery'
import ResultsTable from './ResultsTable'
import SingleImageInspect from './SingleImageInspect'
import { sendBatchInspection } from '@/lib/api'
import type { BatchItemResult } from '@/lib/types'

type Tab = 'single' | 'batch'

export default function DashboardClient() {
  const [tab, setTab] = useState<Tab>('single')
  const [files, setFiles] = useState<File[]>([])
  const [loading, setLoading] = useState(false)
  const [progress, setProgress] = useState({ done: 0, total: 0 })
  const [results, setResults] = useState<BatchItemResult[]>([])
  const [summary, setSummary] = useState<{
    total: number
    passed: number
    failed: number
    error_count: number
    avg_severity: number
  } | null>(null)
  const [error, setError] = useState<string | null>(null)

  async function handleInspect() {
    if (!files.length) return
    setLoading(true)
    setError(null)
    setProgress({ done: 0, total: files.length })
    try {
      const res = await sendBatchInspection(files, (done, total) =>
        setProgress({ done, total })
      )
      setSummary({
        total: res.total,
        passed: res.passed,
        failed: res.failed,
        error_count: res.error_count,
        avg_severity: res.avg_severity,
      })
      setResults(res.results)
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Unknown error')
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="space-y-8 max-w-6xl mx-auto">
      <div className="flex gap-1 bg-muted p-1 rounded-lg w-fit">
        {(['single', 'batch'] as Tab[]).map((t) => (
          <button
            key={t}
            onClick={() => setTab(t)}
            className={`px-4 py-2 rounded-md text-sm font-medium transition-colors ${
              tab === t
                ? 'bg-background shadow-sm text-foreground'
                : 'text-muted-foreground hover:text-foreground'
            }`}
          >
            {t === 'single' ? 'Single Image' : 'Batch Inspection'}
          </button>
        ))}
      </div>

      {tab === 'single' ? (
        <SingleImageInspect />
      ) : (
        <div className="space-y-8">
          <div className="rounded-lg border bg-card p-6 space-y-4">
            <h2 className="text-lg font-semibold">Batch Inspection</h2>
            <BatchUploader onFilesSelected={setFiles} disabled={loading} />
            {loading && <ProgressBar done={progress.done} total={progress.total} />}
            {error && <p className="text-destructive text-sm">{error}</p>}
            <button
              onClick={handleInspect}
              disabled={!files.length || loading}
              className="px-4 py-2 bg-primary text-primary-foreground rounded-md text-sm disabled:opacity-50 hover:bg-primary/90 transition-colors"
            >
              {loading
                ? 'Inspecting…'
                : `Inspect ${files.length} Image${files.length !== 1 ? 's' : ''}`}
            </button>
          </div>

          {results.length > 0 && (
            <>
              <div>
                <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
                  <h2 className="text-lg font-semibold">Results — {results.length} images</h2>
                  {summary && (
                    <div className="flex flex-wrap gap-2 text-xs text-muted-foreground">
                      <span className="rounded-full border px-3 py-1">PASS {summary.passed}</span>
                      <span className="rounded-full border px-3 py-1">FAIL {summary.failed}</span>
                      <span className="rounded-full border px-3 py-1">
                        Errors {summary.error_count}
                      </span>
                      <span className="rounded-full border px-3 py-1">
                        Avg severity {summary.avg_severity}
                      </span>
                    </div>
                  )}
                </div>
                <ResultGallery results={results} />
              </div>
              <ResultsTable results={results} />
            </>
          )}
        </div>
      )}
    </div>
  )
}
