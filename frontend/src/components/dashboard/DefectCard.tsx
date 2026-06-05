import type { BatchItemResult } from '@/lib/types'
import PassFailBadge from '@/components/shared/PassFailBadge'
import SeverityBar from '@/components/shared/SeverityBar'
import { formatConfidence } from '@/lib/utils'
import Link from 'next/link'

interface Props {
  inspection: BatchItemResult
}

export default function DefectCard({ inspection }: Props) {
  const href = inspection.inspection_id ? `/history/${inspection.inspection_id}` : '#'
  return (
    <Link href={href} className="block">
      <div className="border rounded-lg overflow-hidden bg-card hover:shadow-md transition-shadow">
        <div className="aspect-square bg-muted relative overflow-hidden">
          {inspection.annotated_image_url ? (
            <img
              src={inspection.annotated_image_url}
              alt={inspection.filename}
              className="w-full h-full object-contain"
            />
          ) : (
            <div className="flex items-center justify-center h-full text-muted-foreground text-xs">
              No image
            </div>
          )}
          <div className="absolute top-2 right-2">
            <PassFailBadge value={inspection.pass_fail} />
          </div>
        </div>
        <div className="p-3 space-y-2">
          <p className="text-xs font-medium truncate" title={inspection.filename}>
            {inspection.filename}
          </p>
          {inspection.top_class && (
            <p className="text-xs text-muted-foreground">
              {inspection.top_class}
              {inspection.top_confidence != null &&
                ` — ${formatConfidence(inspection.top_confidence)}`}
            </p>
          )}
          <SeverityBar value={inspection.severity_score} />
        </div>
      </div>
    </Link>
  )
}
