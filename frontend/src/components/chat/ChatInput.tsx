'use client'
import { useState, useRef } from 'react'
import { Paperclip, Send, X } from 'lucide-react'
import { cn } from '@/lib/utils'

interface Props {
  onSend: (message: string, image?: File) => void
  loading: boolean
}

export default function ChatInput({ onSend, loading }: Props) {
  const [text, setText] = useState('')
  const [image, setImage] = useState<File | null>(null)
  const [preview, setPreview] = useState<string | null>(null)
  const fileRef = useRef<HTMLInputElement>(null)

  function handleFile(e: React.ChangeEvent<HTMLInputElement>) {
    const f = e.target.files?.[0]
    if (!f) return
    setImage(f)
    setPreview(URL.createObjectURL(f))
  }

  function handleRemoveImage() {
    setImage(null)
    setPreview(null)
    if (fileRef.current) fileRef.current.value = ''
  }

  function handleSubmit(e: React.FormEvent) {
    e.preventDefault()
    if (!text.trim() && !image) return
    onSend(text.trim(), image ?? undefined)
    setText('')
    setImage(null)
    setPreview(null)
    if (fileRef.current) fileRef.current.value = ''
  }

  return (
    <form onSubmit={handleSubmit} className="space-y-2">
      {preview && (
        <div className="relative inline-block">
          <img src={preview} alt="preview" className="h-20 w-20 object-cover rounded-md border" />
          <button
            type="button"
            onClick={handleRemoveImage}
            className="absolute -top-1 -right-1 bg-destructive text-destructive-foreground rounded-full p-0.5"
          >
            <X className="h-3 w-3" />
          </button>
        </div>
      )}
      <div className="flex items-end gap-2">
        <button
          type="button"
          onClick={() => fileRef.current?.click()}
          className="p-2 rounded-md hover:bg-accent text-muted-foreground"
        >
          <Paperclip className="h-5 w-5" />
        </button>
        <input
          ref={fileRef}
          type="file"
          accept="image/*"
          onChange={handleFile}
          className="hidden"
        />
        <textarea
          value={text}
          onChange={(e) => setText(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === 'Enter' && !e.shiftKey) {
              e.preventDefault()
              handleSubmit(e)
            }
          }}
          placeholder={image ? 'Ask about this image...' : 'Ask a question or upload an EL image...'}
          rows={1}
          className="flex-1 resize-none rounded-md border px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-primary min-h-[40px] max-h-[120px]"
        />
        <button
          type="submit"
          disabled={loading || (!text.trim() && !image)}
          className={cn(
            'p-2 rounded-md transition-colors',
            loading || (!text.trim() && !image)
              ? 'text-muted-foreground cursor-not-allowed'
              : 'bg-primary text-primary-foreground hover:bg-primary/90'
          )}
        >
          <Send className="h-5 w-5" />
        </button>
      </div>
    </form>
  )
}
