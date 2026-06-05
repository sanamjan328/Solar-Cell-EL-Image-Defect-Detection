'use client'
import { useRef, useEffect } from 'react'
import { useChat } from '@/hooks/useChat'
import MessageBubble from './MessageBubble'
import ChatInput from './ChatInput'

export default function ChatWindow() {
  const { messages, loading, error, send } = useChat()
  const bottomRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages])

  return (
    <div className="flex flex-col h-full max-w-3xl mx-auto">
      <div className="flex-1 overflow-y-auto space-y-4 pb-4">
        {messages.length === 0 && (
          <div className="flex flex-col items-center justify-center h-full text-center text-muted-foreground pt-20">
            <p className="text-lg font-medium">Solar Cell Defect Inspector</p>
            <p className="text-sm mt-2">
              Upload an EL image and ask a question, or query your inspection history.
            </p>
          </div>
        )}
        {messages.map((msg, i) => (
          <MessageBubble key={i} message={msg} />
        ))}
        {loading && (
          <div className="flex justify-start">
            <div className="bg-muted rounded-2xl px-4 py-3 text-sm text-muted-foreground animate-pulse">
              Analyzing...
            </div>
          </div>
        )}
        {error && <div className="text-center text-destructive text-sm">{error}</div>}
        <div ref={bottomRef} />
      </div>
      <div className="border-t pt-4">
        <ChatInput onSend={send} loading={loading} />
      </div>
    </div>
  )
}
