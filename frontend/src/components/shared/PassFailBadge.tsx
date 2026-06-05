import { cn } from '@/lib/utils'

interface Props {
  value?: 'PASS' | 'FAIL' | null
}

export default function PassFailBadge({ value }: Props) {
  if (!value) return null
  return (
    <span
      className={cn(
        'inline-flex items-center px-2.5 py-0.5 rounded-full text-xs font-medium',
        value === 'PASS' ? 'bg-green-100 text-green-800' : 'bg-red-100 text-red-800'
      )}
    >
      {value}
    </span>
  )
}
