'use client'
import { useState, useRef } from 'react'
import { Upload, X, Loader2 } from 'lucide-react'
import InspectionResultPanel from './InspectionResultPanel'
import { inspectSingleImage } from '@/lib/api'
import type { InspectionResult } from '@/lib/types'

export default function SingleImageInspect() {
  const [file, setFile] = useState<File | null>(null)
  const [preview, setPreview] = useState<string | null>(null)
  const [loading, setLoading] = useState(false)
  const [result, setResult] = useState<InspectionResult | null>(null)
  const [error, setError] = useState<string | null>(null)
  const inputRef = useRef<HTMLInputElement>(null)

  function handleFile(f: File) {
    setFile(f)
    setPreview(URL.createObjectURL(f))
    setResult(null)
    setError(null)
  }

  function handleRemove() {
    setFile(null)
    setPreview(null)
    setResult(null)
    setError(null)
    if (inputRef.current) inputRef.current.value = ''
  }

  function handleDrop(e: React.DragEvent) {
    e.preventDefault()
    const f = e.dataTransfer.files?.[0]
    if (f && f.type.startsWith('image/')) handleFile(f)
  }

  async function handleInspect() {
    if (!file) return
    setLoading(true)
    setError(null)
    try {
      const res = await inspectSingleImage(file)
      setResult(res)
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Unknown error')
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="space-y-6">
      <div className="rounded-lg border bg-card p-6 space-y-4">
        <div>
          <h2 className="text-lg font-semibold">Single Image Inspection</h2>
          <p className="text-sm text-muted-foreground mt-1">
            Upload one EL image to run the full pipeline: CLAHE → classify → detect → severity.
          </p>
        </div>

        {!preview ? (
          <label
            className="flex flex-col items-center justify-center h-48 border-2 border-dashed rounded-lg cursor-pointer hover:bg-accent/30 transition-colors"
            onDrop={handleDrop}
            onDragOver={(e) => e.preventDefault()}
          >
            <Upload className="h-8 w-8 text-muted-foreground mb-2" />
            <p className="text-sm text-muted-foreground">
              Drag & drop or click to upload
            </p>
            <p className="text-xs text-muted-foreground mt-1">PNG, JPEG, BMP, TIFF</p>
            <input
              ref={inputRef}
              type="file"
              accept="image/*"
              className="hidden"
              onChange={(e) => {
                const f = e.target.files?.[0]
                if (f) handleFile(f)
              }}
            />
          </label>
        ) : (
          <div className="flex items-start gap-4">
            <div className="relative inline-block">
              <img
                src={preview}
                alt="preview"
                className="max-h-48 max-w-xs rounded-lg object-contain border"
              />
              <button
                type="button"
                onClick={handleRemove}
                className="absolute -top-2 -right-2 bg-destructive text-destructive-foreground rounded-full p-1 hover:bg-destructive/90"
              >
                <X className="h-3 w-3" />
              </button>
            </div>
            <div className="pt-1">
              <p className="text-sm font-medium truncate max-w-xs">{file?.name}</p>
              <p className="text-xs text-muted-foreground mt-1">
                {file ? `${(file.size / 1024).toFixed(1)} KB` : ''}
              </p>
            </div>
          </div>
        )}

        {error && (
          <p className="text-destructive text-sm bg-destructive/10 rounded px-3 py-2">
            {error}
          </p>
        )}

        <button
          onClick={handleInspect}
          disabled={!file || loading}
          className="inline-flex items-center gap-2 px-4 py-2 bg-primary text-primary-foreground rounded-md text-sm font-medium disabled:opacity-50 hover:bg-primary/90 transition-colors"
        >
          {loading && <Loader2 className="h-4 w-4 animate-spin" />}
          {loading ? 'Inspecting…' : 'Inspect Image'}
        </button>
      </div>

      {loading && (
        <div className="rounded-lg border bg-card p-8 flex flex-col items-center justify-center gap-3 text-muted-foreground">
          <Loader2 className="h-8 w-8 animate-spin" />
          <p className="text-sm">Running pipeline: CLAHE → classify → detect → severity…</p>
        </div>
      )}

      {result && !loading && <InspectionResultPanel result={result} />}
    </div>
  )
}
