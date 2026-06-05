import { useState, useCallback } from 'react'
import { getChatHistory, sendChatMessage } from '@/lib/api'
import type { ChatResponse, LocalMessage } from '@/lib/types'

function toLocalTimestamp(ts: string): Date {
  const d = new Date(ts)
  return Number.isNaN(d.getTime()) ? new Date() : d
}

export function useChat() {
  const [messages, setMessages] = useState<LocalMessage[]>([])
  const [recoveredMessages, setRecoveredMessages] = useState<LocalMessage[]>([])
  const [recoveredLabel, setRecoveredLabel] = useState<string | null>(null)
  const [loading, setLoading] = useState(false)
  const [loadingHistory, setLoadingHistory] = useState(false)
  const [error, setError] = useState<string | null>(null)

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
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Unknown error')
    } finally {
      setLoading(false)
    }
  }, [])

  const loadHistory = useCallback(
    async (params: { year?: number; month?: number; day?: number }) => {
      setLoadingHistory(true)
      setError(null)
      try {
        const data = await getChatHistory({ limit: 200, ...params })
        const loaded: LocalMessage[] = data.items.map((item) => ({
          role: item.role as 'user' | 'assistant',
          content: item.content,
          timestamp: toLocalTimestamp(item.created_at),
          persistedId: item.id,
        }))
        setRecoveredMessages(loaded)
        const parts: string[] = []
        if (params.year) parts.push(String(params.year))
        if (params.month)
          parts.push(
            new Date(2000, params.month - 1).toLocaleString('default', { month: 'long' })
          )
        if (params.day) parts.push(`Day ${params.day}`)
        setRecoveredLabel(parts.length > 0 ? parts.join(' · ') : 'All time')
      } catch (e) {
        setError(e instanceof Error ? e.message : 'Unknown error')
      } finally {
        setLoadingHistory(false)
      }
    },
    []
  )

  const clearHistory = useCallback(() => {
    setRecoveredMessages([])
    setRecoveredLabel(null)
  }, [])

  return {
    messages,
    recoveredMessages,
    recoveredLabel,
    loading,
    loadingHistory,
    error,
    send,
    loadHistory,
    clearHistory,
  }
}
