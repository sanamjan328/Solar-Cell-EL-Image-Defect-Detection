import type { InspectionResult } from '@/lib/types'
import PassFailBadge from '@/components/shared/PassFailBadge'
import SeverityBar from '@/components/shared/SeverityBar'
import { formatConfidence } from '@/lib/utils'
import { getReportUrl } from '@/lib/api'
import Link from 'next/link'
import { ExternalLink, Download } from 'lucide-react'

interface Props {
  result: InspectionResult
}

export default function InspectionResultPanel({ result }: Props) {
  return (
    <div className="rounded-lg border bg-card overflow-hidden">
      <div className="p-4 border-b flex items-center justify-between flex-wrap gap-3">
        <div className="flex items-center gap-3">
          <h3 className="font-semibold">Inspection Result</h3>
          <PassFailBadge value={result.pass_fail} />
        </div>
        <div className="flex items-center gap-3">
          {result.inspection_id && (
            <>
              <Link
                href={`/history/${result.inspection_id}`}
                className="text-xs text-primary hover:underline flex items-center gap-1"
              >
                Full detail <ExternalLink className="h-3 w-3" />
              </Link>
              <a
                href={getReportUrl(result.inspection_id)}
                target="_blank"
                rel="noreferrer"
                className="text-xs text-muted-foreground hover:text-primary flex items-center gap-1"
              >
                <Download className="h-3 w-3" /> Report
              </a>
            </>
          )}
        </div>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 divide-y md:divide-y-0 md:divide-x">
        <div className="p-4 bg-muted/30 flex items-center justify-center">
          {result.annotated_image_url ? (
            <img
              src={result.annotated_image_url}
              alt="annotated inspection"
              className="w-full rounded-md object-contain max-h-80"
            />
          ) : (
            <div className="flex items-center justify-center h-48 w-full text-muted-foreground text-sm rounded-md border border-dashed">
              No annotated image
            </div>
          )}
        </div>

        <div className="p-4 space-y-5">
          <div>
            <p className="text-xs font-medium text-muted-foreground uppercase tracking-wide mb-1">
              Classification
            </p>
            {result.top_class ? (
              <p className="text-base font-semibold">
                {result.top_class}
                {result.top_confidence != null && (
                  <span className="text-muted-foreground text-sm font-normal ml-2">
                    {formatConfidence(result.top_confidence)}
                  </span>
                )}
              </p>
            ) : (
              <p className="text-sm text-muted-foreground">No classification</p>
            )}
          </div>

          <div>
            <p className="text-xs font-medium text-muted-foreground uppercase tracking-wide mb-2">
              Severity Score
            </p>
            <SeverityBar value={result.severity_score} />
          </div>

          <div>
            <p className="text-xs font-medium text-muted-foreground uppercase tracking-wide mb-2">
              Detections ({result.detections?.length ?? 0})
            </p>
            {result.detections && result.detections.length > 0 ? (
              <div className="space-y-1 max-h-36 overflow-y-auto pr-1">
                {result.detections.map((d, i) => (
                  <div
                    key={i}
                    className="flex items-center justify-between text-xs bg-muted rounded px-2 py-1.5"
                  >
                    <span className="font-medium">{d.label}</span>
                    <span className="text-muted-foreground tabular-nums">
                      {formatConfidence(d.conf)}
                    </span>
                  </div>
                ))}
              </div>
            ) : (
              <p className="text-sm text-muted-foreground">No defects detected</p>
            )}
          </div>

          {result.all_classes && result.all_classes.length > 0 && (
            <div>
              <p className="text-xs font-medium text-muted-foreground uppercase tracking-wide mb-2">
                Top Classes
              </p>
              <div className="space-y-1 max-h-32 overflow-y-auto pr-1">
                {[...result.all_classes]
                  .sort((a, b) => b.confidence - a.confidence)
                  .slice(0, 5)
                  .map((c, i) => (
                    <div key={i} className="flex items-center justify-between text-xs">
                      <span className={i === 0 ? 'font-medium' : 'text-muted-foreground'}>
                        {c.class_name}
                      </span>
                      <span className="text-muted-foreground tabular-nums">
                        {formatConfidence(c.confidence)}
                      </span>
                    </div>
                  ))}
              </div>
            </div>
          )}

          {result.analysis_summary?.contour_count ? (
            <div>
              <p className="text-xs font-medium text-muted-foreground uppercase tracking-wide mb-1">
                Analysis
              </p>
              <p className="text-sm">
                {result.analysis_summary.contour_count} contour measurement
                {result.analysis_summary.contour_count > 1 ? 's' : ''}
              </p>
            </div>
          ) : null}
        </div>
      </div>
    </div>
  )
}
