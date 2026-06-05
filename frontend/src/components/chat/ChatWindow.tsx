'use client'
import { useRef, useEffect, useState } from 'react'
import { useChat } from '@/hooks/useChat'
import MessageBubble from './MessageBubble'
import ChatInput from './ChatInput'
import { ChevronDown, ChevronUp, History, X } from 'lucide-react'

const MONTHS = [
  'January', 'February', 'March', 'April', 'May', 'June',
  'July', 'August', 'September', 'October', 'November', 'December',
]

const CURRENT_YEAR = new Date().getFullYear()
const YEARS = Array.from({ length: 6 }, (_, i) => CURRENT_YEAR - i)

export default function ChatWindow() {
  const {
    messages,
    recoveredMessages,
    recoveredLabel,
    loading,
    loadingHistory,
    error,
    send,
    loadHistory,
    clearHistory,
  } = useChat()

  const bottomRef = useRef<HTMLDivElement>(null)
  const [showRecover, setShowRecover] = useState(false)
  const [year, setYear] = useState('')
  const [month, setMonth] = useState('')
  const [day, setDay] = useState('')

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages, recoveredMessages])

  async function handleLoad() {
    await loadHistory({
      year: year ? Number(year) : undefined,
      month: month ? Number(month) : undefined,
      day: day ? Number(day) : undefined,
    })
    setShowRecover(false)
  }

  const isEmpty = messages.length === 0 && recoveredMessages.length === 0

  return (
    <div className="flex flex-col h-full max-w-3xl mx-auto">

      {/* ── Recover history bar ─────────────────────────────────────── */}
      <div className="border-b pb-1 mb-1">
        <button
          onClick={() => setShowRecover((v) => !v)}
          className="flex items-center gap-1.5 text-xs text-muted-foreground hover:text-foreground px-1 py-2 transition-colors"
        >
          <History className="h-3.5 w-3.5" />
          Recover history
          {showRecover ? <ChevronUp className="h-3 w-3" /> : <ChevronDown className="h-3 w-3" />}
        </button>

        {showRecover && (
          <div className="flex flex-wrap items-end gap-3 px-1 pb-3">
            <div className="flex flex-col gap-1">
              <label className="text-xs text-muted-foreground">Year</label>
              <select
                value={year}
                onChange={(e) => setYear(e.target.value)}
                className="border rounded-md text-sm px-2 py-1.5 focus:outline-none focus:ring-2 focus:ring-primary bg-background"
              >
                <option value="">Any</option>
                {YEARS.map((y) => (
                  <option key={y} value={y}>{y}</option>
                ))}
              </select>
            </div>

            <div className="flex flex-col gap-1">
              <label className="text-xs text-muted-foreground">Month</label>
              <select
                value={month}
                onChange={(e) => setMonth(e.target.value)}
                className="border rounded-md text-sm px-2 py-1.5 focus:outline-none focus:ring-2 focus:ring-primary bg-background"
              >
                <option value="">Any</option>
                {MONTHS.map((m, i) => (
                  <option key={i + 1} value={i + 1}>{m}</option>
                ))}
              </select>
            </div>

            <div className="flex flex-col gap-1">
              <label className="text-xs text-muted-foreground">Day</label>
              <input
                type="number"
                min={1}
                max={31}
                value={day}
                onChange={(e) => setDay(e.target.value)}
                placeholder="Any"
                className="border rounded-md text-sm px-2 py-1.5 w-20 focus:outline-none focus:ring-2 focus:ring-primary bg-background"
              />
            </div>

            <button
              onClick={handleLoad}
              disabled={loadingHistory}
              className="px-4 py-1.5 rounded-md text-sm font-medium bg-primary text-primary-foreground hover:bg-primary/90 disabled:opacity-50 transition-colors"
            >
              {loadingHistory ? 'Loading…' : 'Load'}
            </button>
          </div>
        )}
      </div>

      {/* ── Message area ────────────────────────────────────────────── */}
      <div className="flex-1 overflow-y-auto space-y-4 pb-4">

        {isEmpty && (
          <div className="flex flex-col items-center justify-center h-full text-center text-muted-foreground pt-20">
            <p className="text-lg font-medium">Solar Cell Defect Inspector</p>
            <p className="text-sm mt-2">
              Upload an EL image and ask a question, or query your inspection history.
            </p>
          </div>
        )}

        {/* Recovered messages */}
        {recoveredMessages.length > 0 && (
          <>
            <div className="flex items-center gap-2 py-1 select-none">
              <div className="flex-1 border-t border-dashed border-muted-foreground/40" />
              <span className="flex items-center gap-1 text-xs text-muted-foreground whitespace-nowrap">
                <History className="h-3 w-3" />
                Recovered · {recoveredLabel}
              </span>
              <button
                onClick={clearHistory}
                title="Clear recovered history"
                className="text-muted-foreground hover:text-foreground transition-colors"
              >
                <X className="h-3.5 w-3.5" />
              </button>
              <div className="flex-1 border-t border-dashed border-muted-foreground/40" />
            </div>

            {recoveredMessages.map((msg, i) => (
              <MessageBubble key={`r-${i}`} message={msg} />
            ))}

            {messages.length > 0 && (
              <div className="flex items-center gap-2 py-1 select-none">
                <div className="flex-1 border-t border-muted-foreground/20" />
                <span className="text-xs text-muted-foreground whitespace-nowrap">Current session</span>
                <div className="flex-1 border-t border-muted-foreground/20" />
              </div>
            )}
          </>
        )}

        {/* Current session messages */}
        {messages.map((msg, i) => (
          <MessageBubble key={`s-${i}`} message={msg} />
        ))}

        {loading && (
          <div className="flex justify-start">
            <div className="bg-muted rounded-2xl px-4 py-3 text-sm text-muted-foreground animate-pulse">
              Analyzing…
            </div>
          </div>
        )}
        {error && (
          <div className="text-center text-destructive text-sm">{error}</div>
        )}
        <div ref={bottomRef} />
      </div>

      {/* ── Input ───────────────────────────────────────────────────── */}
      <div className="border-t pt-4">
        <ChatInput onSend={send} loading={loading} />
      </div>
    </div>
  )
}
