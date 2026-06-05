'use client'
import { useCallback, useState } from 'react'
import { Upload, X } from 'lucide-react'
import { cn } from '@/lib/utils'

interface Props {
  onFilesSelected: (files: File[]) => void
  disabled?: boolean
}

export default function BatchUploader({ onFilesSelected, disabled }: Props) {
  const [files, setFiles] = useState<File[]>([])
  const [dragging, setDragging] = useState(false)

  function addFiles(newFiles: File[]) {
    const updated = [...files, ...newFiles]
    setFiles(updated)
    onFilesSelected(updated)
  }

  function removeFile(i: number) {
    const updated = files.filter((_, idx) => idx !== i)
    setFiles(updated)
    onFilesSelected(updated)
  }

  const onDrop = useCallback(
    (e: React.DragEvent) => {
      e.preventDefault()
      setDragging(false)
      const dropped = Array.from(e.dataTransfer.files).filter((f) => f.type.startsWith('image/'))
      if (dropped.length) addFiles(dropped)
    },
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [files]
  )

  return (
    <div className="space-y-4">
      <label
        className={cn(
          'flex flex-col items-center justify-center w-full h-40 border-2 border-dashed rounded-lg cursor-pointer transition-colors',
          dragging ? 'border-primary bg-primary/5' : 'border-border hover:border-primary/50',
          disabled && 'opacity-50 cursor-not-allowed'
        )}
        onDragOver={(e) => {
          e.preventDefault()
          setDragging(true)
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={onDrop}
      >
        <Upload className="h-8 w-8 text-muted-foreground mb-2" />
        <p className="text-sm text-muted-foreground">Drag & drop EL images or click to browse</p>
        <p className="text-xs text-muted-foreground/60 mt-1">PNG, JPG accepted</p>
        <input
          type="file"
          multiple
          accept="image/*"
          className="hidden"
          disabled={disabled}
          onChange={(e) => {
            const selected = Array.from(e.target.files ?? [])
            if (selected.length) addFiles(selected)
          }}
        />
      </label>

      {files.length > 0 && (
        <div className="space-y-1 max-h-36 overflow-y-auto">
          <p className="text-xs text-muted-foreground font-medium">
            {files.length} file{files.length > 1 ? 's' : ''} selected
          </p>
          {files.map((f, i) => (
            <div
              key={i}
              className="flex items-center justify-between text-xs bg-muted rounded px-2 py-1"
            >
              <span className="truncate max-w-[200px]">{f.name}</span>
              <button
                type="button"
                onClick={() => removeFile(i)}
                className="ml-2 text-muted-foreground hover:text-destructive"
              >
                <X className="h-3 w-3" />
              </button>
            </div>
          ))}
        </div>
      )}
    </div>
  )
}
