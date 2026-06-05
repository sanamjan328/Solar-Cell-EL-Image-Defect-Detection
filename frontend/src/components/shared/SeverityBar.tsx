interface Props {
  value?: number | null
  className?: string
}

export default function SeverityBar({ value, className }: Props) {
  if (value == null) return null
  const color =
    value > 75
      ? 'bg-red-500'
      : value > 50
        ? 'bg-orange-400'
        : value > 25
          ? 'bg-yellow-400'
          : 'bg-green-500'
  return (
    <div className={`flex items-center gap-2 ${className ?? ''}`}>
      <div className="flex-1 h-2 rounded-full bg-gray-200 overflow-hidden">
        <div className={`h-full rounded-full ${color}`} style={{ width: `${value}%` }} />
      </div>
      <span className="text-xs text-muted-foreground w-8 text-right">{value}</span>
    </div>
  )
}
