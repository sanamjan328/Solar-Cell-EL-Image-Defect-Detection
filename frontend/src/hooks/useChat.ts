import { useState, useCallback } from 'react'
import useSWR from 'swr'

import { getChatHistory, sendChatMessage } from '@/lib/api'
import type { ChatResponse, LocalMessage } from '@/lib/types'

const fetchHistory = () => getChatHistory({ limit: 100 })

function toLocalTimestamp(timestamp: string): Date {
  const date = new Date(timestamp)
  return Number.isNaN(date.getTime()) ? new Date() : date
}

export function useChat() {
  const [messages, setMessages] = useState<LocalMessage[]>([])
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const { data: history, mutate } = useSWR('chat-history', fetchHistory, {
    revalidateOnFocus: false,
  })

  const persistedMessages: LocalMessage[] = (history?.items ?? []).map((item) => ({
    role: item.role,
    content: item.content,
    timestamp: toLocalTimestamp(item.created_at),
    persistedId: item.id,
  }))

  const combinedMessages = [...persistedMessages, ...messages]

  const send = useCallback(async (content: string, image?: File) => {
    const userMsg: LocalMessage = {
      role: 'user',
      content,
      image,
      imagePreview: image ? URL.createObjectURL(image) : undefined,
      timestamp: new Date(),
    }
    setMessages((prev) => [...prev, userMsg])
    setLoading(true)
    setError(null)
    try {
      const res: ChatResponse = await sendChatMessage(content, image)
      const assistantMsg: LocalMessage = {
        role: 'assistant',
        content: res.answer,
        inspection: image ? res : undefined,
        timestamp: new Date(),
      }
      setMessages((prev) => [...prev, assistantMsg])
      await mutate()
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Unknown error')
    } finally {
      setLoading(false)
    }
  }, [mutate])

  return { messages: combinedMessages, loading, error, send }
}
