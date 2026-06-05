import { formatConfidence } from '@/lib/utils'

interface Props {
  label: string
  confidence: number
}

export default function ConfidenceChip({ label, confidence }: Props) {
  return (
    <span className="inline-flex items-center gap-1 bg-blue-50 text-blue-700 text-xs px-2 py-0.5 rounded-full border border-blue-200">
      <span className="font-medium">{label}</span>
      <span className="text-blue-500">— {formatConfidence(confidence)}</span>
    </span>
  )
}
