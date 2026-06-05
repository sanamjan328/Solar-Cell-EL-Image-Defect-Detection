import type {
  BatchResponse,
  ChatHistoryResponse,
  ChatResponse,
  HistoryResponse,
  Inspection,
  InspectionResult,
} from './types'

export async function sendChatMessage(message: string, image?: File): Promise<ChatResponse> {
  const form = new FormData()
  form.append('message', message)
  if (image) form.append('image', image)
  const res = await fetch('/api/chat', { method: 'POST', body: form })
  if (!res.ok) throw new Error(await res.text())
  return res.json()
}

export async function inspectSingleImage(image: File): Promise<InspectionResult> {
  const form = new FormData()
  form.append('file', image)
  const res = await fetch('/api/inspect', { method: 'POST', body: form })
  if (!res.ok) throw new Error(await res.text())
  return res.json()
}

export async function sendBatchInspection(
  images: File[],
  onProgress?: (done: number, total: number) => void
): Promise<BatchResponse> {
  const form = new FormData()
  images.forEach((f) => form.append('images', f))
  const res = await fetch('/api/batch', { method: 'POST', body: form })
  if (!res.ok) throw new Error(await res.text())
  const data = await res.json()
  onProgress?.(images.length, images.length)
  return data
}

export async function getInspections(params: {
  limit?: number
  offset?: number
  source?: string
  pass_fail?: string
}): Promise<HistoryResponse> {
  const query = new URLSearchParams()
  if (params.limit) query.set('limit', String(params.limit))
  if (params.offset) query.set('offset', String(params.offset))
  if (params.source) query.set('source', params.source)
  if (params.pass_fail) query.set('pass_fail', params.pass_fail)
  const res = await fetch(`/api/history?${query}`)
  if (!res.ok) throw new Error(await res.text())
  return res.json()
}

export async function getInspectionById(id: number): Promise<Inspection> {
  const res = await fetch(`/api/history/${id}`)
  if (!res.ok) throw new Error(await res.text())
  return res.json()
}

export async function getChatHistory(params?: {
  limit?: number
  inspection_id?: number
  year?: number
  month?: number
  day?: number
}): Promise<ChatHistoryResponse> {
  const query = new URLSearchParams()
  if (params?.limit) query.set('limit', String(params.limit))
  if (params?.inspection_id) query.set('inspection_id', String(params.inspection_id))
  if (params?.year) query.set('year', String(params.year))
  if (params?.month) query.set('month', String(params.month))
  if (params?.day) query.set('day', String(params.day))
  const suffix = query.size ? `?${query.toString()}` : ''
  const res = await fetch(`/api/chat/history${suffix}`)
  if (!res.ok) throw new Error(await res.text())
  return res.json()
}

export async function deleteInspections(ids: number[]): Promise<{ deleted: number }> {
  const res = await fetch('/api/history', {
    method: 'DELETE',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ ids }),
  })
  if (!res.ok) throw new Error(await res.text())
  return res.json()
}

export function getReportUrl(id: number): string {
  return `/api/reports/${id}`
}
