'use client'
import { useInspection } from '@/hooks/useInspections'
import PassFailBadge from '@/components/shared/PassFailBadge'
import SeverityBar from '@/components/shared/SeverityBar'
import ConfidenceChip from '@/components/shared/ConfidenceChip'
import DefectOverlay from '@/components/shared/DefectOverlay'
import { formatDate, formatConfidence } from '@/lib/utils'
import { getReportUrl } from '@/lib/api'
import { Download, ArrowLeft } from 'lucide-react'
import Link from 'next/link'

interface Props {
  id: number
}

export default function InspectionDetail({ id }: Props) {
  const { inspection, isLoading, error } = useInspection(id)

  if (isLoading) return <div className="text-muted-foreground text-sm">Loading…</div>
  if (error || !inspection)
    return <div className="text-destructive text-sm">Inspection not found</div>

  return (
    <div className="max-w-4xl mx-auto space-y-6">
      <div className="flex items-center gap-4">
        <Link href="/history" className="text-muted-foreground hover:text-foreground">
          <ArrowLeft className="h-5 w-5" />
        </Link>
        <h1 className="text-xl font-semibold truncate">{inspection.image_filename}</h1>
        <PassFailBadge value={inspection.pass_fail} />
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
        <div className="space-y-4">
          {inspection.annotated_image_url && inspection.detections ? (
            <DefectOverlay
              src={inspection.annotated_image_url}
              detections={inspection.detections}
              width={480}
            />
          ) : inspection.annotated_image_url ? (
            <img
              src={inspection.annotated_image_url}
              alt="annotated"
              className="rounded-lg border w-full"
            />
          ) : null}
        </div>

        <div className="space-y-4">
          <div className="rounded-lg border bg-card p-4 space-y-3">
            <h2 className="font-semibold text-sm">Inspection Summary</h2>
            <div className="space-y-2 text-sm">
              <div className="flex justify-between">
                <span className="text-muted-foreground">Date</span>
                <span>{formatDate(inspection.created_at)}</span>
              </div>
              <div className="flex justify-between">
                <span className="text-muted-foreground">Source</span>
                <span className="capitalize">{inspection.source}</span>
              </div>
              {inspection.top_class && (
                <div className="flex justify-between">
                  <span className="text-muted-foreground">Top Class</span>
                  <span>
                    {inspection.top_class}{' '}
                    {inspection.top_confidence != null &&
                      `(${formatConfidence(inspection.top_confidence)})`}
                  </span>
                </div>
              )}
              {inspection.severity_score != null && (
                <div>
                  <span className="text-muted-foreground block mb-1">Severity</span>
                  <SeverityBar value={inspection.severity_score} />
                </div>
              )}
            </div>
          </div>

          {inspection.detections && inspection.detections.length > 0 && (
            <div className="rounded-lg border bg-card p-4 space-y-3">
              <h2 className="font-semibold text-sm">
                Detections ({inspection.detections.length})
              </h2>
              <div className="space-y-2">
                {inspection.detections.map((d, i) => (
                  <div key={i} className="flex items-center justify-between">
                    <ConfidenceChip label={d.label} confidence={d.conf} />
                  </div>
                ))}
              </div>
            </div>
          )}

          {inspection.analysis_summary && inspection.analysis_summary.contours.length > 0 && (
            <div className="rounded-lg border bg-card p-4 space-y-3">
              <h2 className="font-semibold text-sm">
                Contour Analysis ({inspection.analysis_summary.contours.length})
              </h2>
              {inspection.analysis_summary.calibration_note && (
                <p className="text-xs text-muted-foreground">
                  {inspection.analysis_summary.calibration_note}
                </p>
              )}
              <div className="space-y-3">
                {inspection.analysis_summary.contours.map((contour, i) => (
                  <div key={i} className="rounded-md border p-3 space-y-2">
                    <div className="flex items-center justify-between text-sm">
                      <span className="font-medium">{contour.label}</span>
                      <span className="text-muted-foreground">
                        area {contour.area_px.toFixed(1)} px²
                      </span>
                    </div>
                    <div className="grid grid-cols-2 gap-2 text-xs text-muted-foreground">
                      {contour.measurements.map((measurement, idx) => (
                        <div key={idx}>
                          {measurement.metric}: {measurement.value} {measurement.unit}
                        </div>
                      ))}
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}

          {inspection.all_classes && inspection.all_classes.length > 0 && (
            <div className="rounded-lg border bg-card p-4 space-y-3">
              <h2 className="font-semibold text-sm">All Classes</h2>
              <div className="space-y-1">
                {inspection.all_classes.slice(0, 5).map((c, i) => (
                  <div key={i} className="flex items-center justify-between text-sm">
                    <span className="text-muted-foreground">{c.class_name}</span>
                    <span>{formatConfidence(c.confidence)}</span>
                  </div>
                ))}
              </div>
            </div>
          )}

          {inspection.chatbot_answer && (
            <div className="rounded-lg border bg-card p-4 space-y-2">
              <h2 className="font-semibold text-sm">AI Analysis</h2>
              {inspection.user_question && (
                <p className="text-xs text-muted-foreground italic">
                  &ldquo;{inspection.user_question}&rdquo;
                </p>
              )}
              <p className="text-sm whitespace-pre-wrap">{inspection.chatbot_answer}</p>
            </div>
          )}

          <a
            href={getReportUrl(inspection.id)}
            target="_blank"
            rel="noreferrer"
            className="flex items-center gap-2 px-4 py-2 border rounded-md text-sm hover:bg-accent transition-colors w-fit"
          >
            <Download className="h-4 w-4" />
            Download HTML Report
          </a>
        </div>
      </div>
    </div>
  )
}
