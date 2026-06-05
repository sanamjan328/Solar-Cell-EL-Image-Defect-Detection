'use client'
import { useEffect, useRef, useState } from 'react'
import type { Detection } from '@/lib/types'

interface Props {
  src: string
  detections: Detection[]
  width?: number
}

const COLORS = ['#ef4444', '#f97316', '#eab308', '#22c55e', '#3b82f6', '#8b5cf6']

export default function DefectOverlay({ src, detections, width = 600 }: Props) {
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const [imgSize, setImgSize] = useState({ w: width, h: width })

  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas) return
    const ctx = canvas.getContext('2d')
    if (!ctx) return

    const img = new Image()
    img.crossOrigin = 'anonymous'
    img.onload = () => {
      const scale = width / img.naturalWidth
      const h = img.naturalHeight * scale
      canvas.width = width
      canvas.height = h
      setImgSize({ w: width, h })
      ctx.drawImage(img, 0, 0, width, h)

      detections.forEach((d, i) => {
        const [x1, y1, x2, y2] = d.bbox
        const color = COLORS[i % COLORS.length]
        ctx.strokeStyle = color
        ctx.lineWidth = 2
        ctx.strokeRect(x1 * scale, y1 * scale, (x2 - x1) * scale, (y2 - y1) * scale)
        ctx.fillStyle = color
        ctx.font = '12px sans-serif'
        ctx.fillText(`${d.label} ${(d.conf * 100).toFixed(0)}%`, x1 * scale, y1 * scale - 4)
      })
    }
    img.src = src
  }, [src, detections, width])

  return (
    <canvas
      ref={canvasRef}
      style={{ width: imgSize.w, height: imgSize.h, maxWidth: '100%' }}
    />
  )
}
