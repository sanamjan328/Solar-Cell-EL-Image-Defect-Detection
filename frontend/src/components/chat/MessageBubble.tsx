import type { LocalMessage } from '@/lib/types'
import InspectionCard from './InspectionCard'
import { formatDate } from '@/lib/utils'

interface Props {
  message: LocalMessage
}

export default function MessageBubble({ message }: Props) {
  const isUser = message.role === 'user'
  return (
    <div className={`flex ${isUser ? 'justify-end' : 'justify-start'}`}>
      <div
        className={`max-w-[80%] rounded-2xl px-4 py-3 text-sm space-y-2 ${
          isUser ? 'bg-primary text-primary-foreground' : 'bg-muted text-foreground'
        }`}
      >
        {message.imagePreview && (
          <img
            src={message.imagePreview}
            alt="uploaded"
            className="rounded-md max-h-48 object-contain"
          />
        )}
        {message.content && <p className="whitespace-pre-wrap">{message.content}</p>}
        {message.inspection && <InspectionCard result={message.inspection} />}
        <p
          className={`text-xs ${isUser ? 'text-primary-foreground/60' : 'text-muted-foreground'}`}
        >
          {formatDate(message.timestamp.toISOString())}
        </p>
      </div>
    </div>
  )
}
