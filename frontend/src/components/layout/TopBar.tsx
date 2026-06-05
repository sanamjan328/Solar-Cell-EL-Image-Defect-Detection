'use client'
import { usePathname } from 'next/navigation'

const titles: Record<string, string> = {
  '/chat': 'AI Chatbot',
  '/dashboard': 'Batch Dashboard',
  '/history': 'Inspection History',
}

export default function TopBar() {
  const pathname = usePathname()
  const title =
    Object.entries(titles).find(([k]) => pathname.startsWith(k))?.[1] ?? 'Solar Inspector'
  return (
    <header className="h-14 border-b flex items-center px-6 bg-card">
      <h1 className="text-base font-semibold">{title}</h1>
    </header>
  )
}
