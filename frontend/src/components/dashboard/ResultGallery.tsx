import type { BatchItemResult } from '@/lib/types'
import DefectCard from './DefectCard'

interface Props {
  results: BatchItemResult[]
}

export default function ResultGallery({ results }: Props) {
  if (results.length === 0) return null
  return (
    <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-5 gap-4">
      {results.map((r) => (
        <DefectCard key={r.inspection_id ?? `${r.index}-${r.filename}`} inspection={r} />
      ))}
    </div>
  )
}
