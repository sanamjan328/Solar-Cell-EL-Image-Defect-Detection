'use client'
import { useState } from 'react'
import type { BatchItemResult } from '@/lib/types'
import PassFailBadge from '@/components/shared/PassFailBadge'
import SeverityBar from '@/components/shared/SeverityBar'
import { formatConfidence } from '@/lib/utils'
import { getReportUrl } from '@/lib/api'
import Link from 'next/link'
import { Download, ArrowUpDown } from 'lucide-react'

type SortKey = 'severity_score' | 'top_confidence' | 'index'

interface Props {
  results: BatchItemResult[]
}

export default function ResultsTable({ results }: Props) {
  const [sortKey, setSortKey] = useState<SortKey>('index')
  const [asc, setAsc] = useState(false)
  const [filter, setFilter] = useState<'ALL' | 'PASS' | 'FAIL'>('ALL')

  const visible = [...results]
    .filter((r) => filter === 'ALL' || r.pass_fail === filter)
    .sort((a, b) => {
      const av = (a[sortKey] ?? 0) as number
      const bv = (b[sortKey] ?? 0) as number
      return asc ? (av > bv ? 1 : -1) : av < bv ? 1 : -1
    })

  function toggleSort(k: SortKey) {
    if (k === sortKey) setAsc(!asc)
    else {
      setSortKey(k)
      setAsc(false)
    }
  }

  if (results.length === 0) return null

  return (
    <div className="space-y-3">
      <div className="flex gap-2 text-sm">
        {(['ALL', 'PASS', 'FAIL'] as const).map((f) => (
          <button
            key={f}
            onClick={() => setFilter(f)}
            className={`px-3 py-1 rounded-md border text-xs ${
              filter === f ? 'bg-primary text-primary-foreground' : 'hover:bg-accent'
            }`}
          >
            {f}
          </button>
        ))}
      </div>
      <div className="overflow-x-auto rounded-lg border">
        <table className="w-full text-sm">
          <thead className="bg-muted">
            <tr>
              <th className="text-left p-3 font-medium">Filename</th>
              <th className="text-left p-3 font-medium">Class</th>
              <th
                className="text-left p-3 font-medium cursor-pointer hover:text-primary"
                onClick={() => toggleSort('top_confidence')}
              >
                <span className="flex items-center gap-1">
                  Confidence <ArrowUpDown className="h-3 w-3" />
                </span>
              </th>
              <th
                className="text-left p-3 font-medium cursor-pointer hover:text-primary"
                onClick={() => toggleSort('severity_score')}
              >
                <span className="flex items-center gap-1">
                  Severity <ArrowUpDown className="h-3 w-3" />
                </span>
              </th>
              <th className="text-left p-3 font-medium">Status</th>
              <th
                className="text-left p-3 font-medium cursor-pointer hover:text-primary"
                onClick={() => toggleSort('index')}
              >
                <span className="flex items-center gap-1">
                  Order <ArrowUpDown className="h-3 w-3" />
                </span>
              </th>
              <th className="p-3"></th>
            </tr>
          </thead>
          <tbody>
            {visible.map((r) => (
              <tr
                key={r.inspection_id ?? `${r.index}-${r.filename}`}
                className="border-t hover:bg-accent/30"
              >
                <td className="p-3">
                  <Link
                    href={r.inspection_id ? `/history/${r.inspection_id}` : '#'}
                    className="hover:underline text-primary"
                  >
                    {r.filename}
                  </Link>
                </td>
                <td className="p-3 text-muted-foreground">{r.top_class ?? '—'}</td>
                <td className="p-3">
                  {r.top_confidence != null ? formatConfidence(r.top_confidence) : '—'}
                </td>
                <td className="p-3 min-w-[120px]">
                  <SeverityBar value={r.severity_score} />
                </td>
                <td className="p-3">
                  <PassFailBadge value={r.pass_fail} />
                </td>
                <td className="p-3 text-muted-foreground text-xs">#{r.index + 1}</td>
                <td className="p-3">
                  {r.inspection_id && !r.error && (
                    <a
                      href={getReportUrl(r.inspection_id)}
                      target="_blank"
                      rel="noreferrer"
                      className="text-muted-foreground hover:text-primary"
                    >
                      <Download className="h-4 w-4" />
                    </a>
                  )}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  )
}
