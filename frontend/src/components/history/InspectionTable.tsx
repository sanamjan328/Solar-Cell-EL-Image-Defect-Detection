'use client'
import { useState } from 'react'
import { useInspections } from '@/hooks/useInspections'
import PassFailBadge from '@/components/shared/PassFailBadge'
import SeverityBar from '@/components/shared/SeverityBar'
import { formatDate } from '@/lib/utils'
import { deleteInspections } from '@/lib/api'
import Link from 'next/link'
import { Search, Trash2 } from 'lucide-react'

export default function InspectionTable() {
  const [search, setSearch] = useState('')
  const [passFailFilter, setPassFailFilter] = useState('')
  const [sourceFilter, setSourceFilter] = useState('')
  const [page, setPage] = useState(0)
  const [selected, setSelected] = useState<Set<number>>(new Set())
  const [deleting, setDeleting] = useState(false)
  const PAGE_SIZE = 20

  const { inspections, count, isLoading, error, mutate } = useInspections({
    limit: PAGE_SIZE,
    offset: page * PAGE_SIZE,
    ...(passFailFilter ? { pass_fail: passFailFilter } : {}),
    ...(sourceFilter ? { source: sourceFilter } : {}),
  })

  const filtered = search
    ? inspections.filter(
        (i) =>
          i.image_filename.toLowerCase().includes(search.toLowerCase()) ||
          i.top_class?.toLowerCase().includes(search.toLowerCase())
      )
    : inspections

  const allFilteredSelected =
    filtered.length > 0 && filtered.every((r) => selected.has(r.id))

  function toggleRow(id: number) {
    setSelected((prev) => {
      const next = new Set(prev)
      next.has(id) ? next.delete(id) : next.add(id)
      return next
    })
  }

  function toggleAll() {
    if (allFilteredSelected) {
      setSelected((prev) => {
        const next = new Set(prev)
        filtered.forEach((r) => next.delete(r.id))
        return next
      })
    } else {
      setSelected((prev) => {
        const next = new Set(prev)
        filtered.forEach((r) => next.add(r.id))
        return next
      })
    }
  }

  async function handleDelete() {
    if (selected.size === 0) return
    const confirmed = window.confirm(
      `Delete ${selected.size} inspection${selected.size === 1 ? '' : 's'}? This cannot be undone.`
    )
    if (!confirmed) return
    setDeleting(true)
    try {
      await deleteInspections(Array.from(selected))
      setSelected(new Set())
      await mutate()
    } catch (err) {
      alert(`Delete failed: ${err instanceof Error ? err.message : String(err)}`)
    } finally {
      setDeleting(false)
    }
  }

  if (error) return <p className="text-destructive text-sm">{String(error)}</p>

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap gap-3 items-center">
        <div className="relative">
          <Search className="absolute left-2 top-2.5 h-4 w-4 text-muted-foreground" />
          <input
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="Search filename or class…"
            className="pl-8 pr-3 py-2 border rounded-md text-sm w-60 focus:outline-none focus:ring-2 focus:ring-primary"
          />
        </div>
        <select
          value={passFailFilter}
          onChange={(e) => {
            setPassFailFilter(e.target.value)
            setPage(0)
          }}
          className="border rounded-md text-sm px-3 py-2 focus:outline-none focus:ring-2 focus:ring-primary"
        >
          <option value="">All Status</option>
          <option value="PASS">PASS</option>
          <option value="FAIL">FAIL</option>
        </select>
        <select
          value={sourceFilter}
          onChange={(e) => {
            setSourceFilter(e.target.value)
            setPage(0)
          }}
          className="border rounded-md text-sm px-3 py-2 focus:outline-none focus:ring-2 focus:ring-primary"
        >
          <option value="">All Sources</option>
          <option value="chatbot">Chatbot</option>
          <option value="dashboard">Dashboard</option>
        </select>

        {selected.size > 0 && (
          <button
            onClick={handleDelete}
            disabled={deleting}
            className="ml-auto flex items-center gap-1.5 px-3 py-2 rounded-md text-sm font-medium bg-destructive text-destructive-foreground hover:bg-destructive/90 disabled:opacity-50"
          >
            <Trash2 className="h-4 w-4" />
            {deleting ? 'Deleting…' : `Delete ${selected.size} selected`}
          </button>
        )}
      </div>

      {isLoading ? (
        <div className="text-muted-foreground text-sm">Loading…</div>
      ) : (
        <div className="rounded-lg border overflow-x-auto">
          <table className="w-full text-sm">
            <thead className="bg-muted">
              <tr>
                <th className="p-3 w-10">
                  <input
                    type="checkbox"
                    checked={allFilteredSelected}
                    onChange={toggleAll}
                    disabled={filtered.length === 0}
                    className="rounded cursor-pointer"
                    aria-label="Select all"
                  />
                </th>
                <th className="text-left p-3 font-medium">Date</th>
                <th className="text-left p-3 font-medium">Source</th>
                <th className="text-left p-3 font-medium">Filename</th>
                <th className="text-left p-3 font-medium">Top Class</th>
                <th className="text-left p-3 font-medium">Severity</th>
                <th className="text-left p-3 font-medium">Status</th>
                <th className="p-3"></th>
              </tr>
            </thead>
            <tbody>
              {filtered.map((r) => (
                <tr
                  key={r.id}
                  className={`border-t hover:bg-accent/30 ${selected.has(r.id) ? 'bg-accent/20' : ''}`}
                >
                  <td className="p-3 w-10">
                    <input
                      type="checkbox"
                      checked={selected.has(r.id)}
                      onChange={() => toggleRow(r.id)}
                      className="rounded cursor-pointer"
                      aria-label={`Select ${r.image_filename}`}
                    />
                  </td>
                  <td className="p-3 text-muted-foreground text-xs whitespace-nowrap">
                    {formatDate(r.created_at)}
                  </td>
                  <td className="p-3">
                    <span className="text-xs px-2 py-0.5 rounded bg-secondary text-secondary-foreground">
                      {r.source}
                    </span>
                  </td>
                  <td className="p-3 max-w-[180px] truncate" title={r.image_filename}>
                    {r.image_filename}
                  </td>
                  <td className="p-3 text-muted-foreground">{r.top_class ?? '—'}</td>
                  <td className="p-3 min-w-[120px]">
                    <SeverityBar value={r.severity_score} />
                  </td>
                  <td className="p-3">
                    <PassFailBadge value={r.pass_fail} />
                  </td>
                  <td className="p-3">
                    <Link href={`/history/${r.id}`} className="text-xs text-primary hover:underline">
                      View
                    </Link>
                  </td>
                </tr>
              ))}
              {filtered.length === 0 && (
                <tr>
                  <td colSpan={8} className="p-6 text-center text-muted-foreground text-sm">
                    No inspections found
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      )}

      <div className="flex gap-2">
        <button
          onClick={() => setPage((p) => Math.max(0, p - 1))}
          disabled={page === 0}
          className="px-3 py-1 border rounded-md text-sm disabled:opacity-40 hover:bg-accent"
        >
          Previous
        </button>
        <span className="px-3 py-1 text-sm text-muted-foreground">
          Page {page + 1} · {count} row{count === 1 ? '' : 's'}
        </span>
        <button
          onClick={() => setPage((p) => p + 1)}
          disabled={inspections.length < PAGE_SIZE || count < PAGE_SIZE}
          className="px-3 py-1 border rounded-md text-sm disabled:opacity-40 hover:bg-accent"
        >
          Next
        </button>
      </div>
    </div>
  )
}
