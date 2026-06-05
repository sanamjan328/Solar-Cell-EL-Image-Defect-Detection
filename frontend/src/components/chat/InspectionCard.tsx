import type { ChatResponse } from '@/lib/types'
import PassFailBadge from '@/components/shared/PassFailBadge'
import SeverityBar from '@/components/shared/SeverityBar'
import { formatConfidence } from '@/lib/utils'
import Link from 'next/link'

interface Props {
  result: ChatResponse
}

export default function InspectionCard({ result }: Props) {
  return (
    <div className="mt-2 rounded-lg border bg-card text-card-foreground p-3 space-y-2 text-sm">
      {result.annotated_image_url && (
        <img
          src={result.annotated_image_url}
          alt="annotated"
          className="w-full rounded-md object-contain max-h-48"
        />
      )}
      <div className="flex items-center justify-between flex-wrap gap-2">
        {result.top_class && (
          <span className="font-medium">
            {result.top_class}
            {result.top_confidence != null && (
              <span className="text-muted-foreground ml-1 text-xs">
                ({formatConfidence(result.top_confidence)})
              </span>
            )}
          </span>
        )}
        <PassFailBadge value={result.pass_fail} />
      </div>
      {result.severity_score != null && (
        <div>
          <p className="text-xs text-muted-foreground mb-1">Severity</p>
          <SeverityBar value={result.severity_score} />
        </div>
      )}
      {result.detections && result.detections.length > 0 && (
        <p className="text-xs text-muted-foreground">
          {result.detections.length} detection{result.detections.length > 1 ? 's' : ''}
        </p>
      )}
      {result.analysis_summary?.contour_count ? (
        <p className="text-xs text-muted-foreground">
          {result.analysis_summary.contour_count} contour measurement
          {result.analysis_summary.contour_count > 1 ? 's' : ''}
        </p>
      ) : null}
      {result.inspection_id ? (
        <Link
          href={`/history/${result.inspection_id}`}
          className="inline-flex text-xs text-primary hover:underline"
        >
          Open full inspection
        </Link>
      ) : null}
    </div>
  )
}
