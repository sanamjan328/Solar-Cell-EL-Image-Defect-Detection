export interface Detection {
  label: string
  conf: number
  bbox: [number, number, number, number] // [x1, y1, x2, y2]
}

export interface ClassScore {
  class_name: string
  confidence: number
}

export interface Inspection {
  id: number
  created_at: string
  image_filename: string
  image_path: string
  annotated_image_url?: string | null
  source: 'chatbot' | 'dashboard'
  user_question?: string
  top_class?: string
  top_confidence?: number
  all_classes?: ClassScore[]
  detections?: Detection[]
  analysis_summary?: {
    contour_count: number
    calibration_note?: string | null
    contours: Array<{
      label: string
      bbox: [number, number, number, number]
      area_px: number
      perimeter_px: number
      point_count: number
      measurements: Array<{
        metric: string
        value: number
        unit: string
        calibrated: boolean
      }>
    }>
  } | null
  severity_score?: number
  pass_fail?: 'PASS' | 'FAIL'
  report_path?: string
  chatbot_answer?: string
}

export interface ChatMessage {
  id: number
  created_at: string
  role: 'user' | 'assistant'
  content: string
  inspection_id?: number
  image_path?: string
}

export interface ChatResponse {
  answer: string
  inspection_id?: number
  annotated_image_url?: string
  detections?: Detection[]
  analysis_summary?: Inspection['analysis_summary']
  pass_fail?: 'PASS' | 'FAIL'
  severity_score?: number
  top_class?: string
  top_confidence?: number
  all_classes?: ClassScore[]
}

export interface BatchItemResult {
  index: number
  filename: string
  inspection_id?: number | null
  id?: number
  image_path?: string | null
  annotated_image_url?: string | null
  top_class?: string | null
  top_confidence?: number | null
  all_classes?: ClassScore[]
  detections?: Detection[]
  analysis_summary?: Inspection['analysis_summary']
  severity_score?: number | null
  pass_fail?: 'PASS' | 'FAIL' | null
  error?: string | null
}

export interface InspectionResult {
  inspection_id: number
  image_path: string
  annotated_image_url: string
  top_class?: string | null
  top_confidence?: number | null
  all_classes: ClassScore[]
  detections: Detection[]
  analysis_summary?: Inspection['analysis_summary']
  severity_score: number
  pass_fail: 'PASS' | 'FAIL'
}

export interface BatchResponse {
  total: number
  passed: number
  failed: number
  error_count: number
  avg_severity: number
  results: BatchItemResult[]
}

export interface HistoryResponse {
  items: Inspection[]
  count: number
}

export interface ChatHistoryResponse {
  count: number
  items: ChatMessage[]
}

export interface LocalMessage {
  role: 'user' | 'assistant'
  content: string
  image?: File
  imagePreview?: string
  inspection?: ChatResponse
  timestamp: Date
  persistedId?: number
}
