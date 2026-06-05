'use client'
import Link from 'next/link'
import { usePathname } from 'next/navigation'
import { MessageSquare, LayoutDashboard, History, Sun } from 'lucide-react'
import { cn } from '@/lib/utils'

const links = [
  { href: '/chat', label: 'AI Chatbot', icon: MessageSquare },
  { href: '/dashboard', label: 'Dashboard', icon: LayoutDashboard },
  { href: '/history', label: 'History', icon: History },
]

export default function Sidebar() {
  const pathname = usePathname()
  return (
    <aside className="w-56 border-r bg-card flex flex-col">
      <div className="flex items-center gap-2 px-4 py-5 border-b">
        <Sun className="h-6 w-6 text-yellow-500" />
        <span className="font-semibold text-sm">Solar Inspector</span>
      </div>
      <nav className="flex-1 p-3 space-y-1">
        {links.map(({ href, label, icon: Icon }) => (
          <Link
            key={href}
            href={href}
            className={cn(
              'flex items-center gap-3 px-3 py-2 rounded-md text-sm transition-colors',
              pathname.startsWith(href)
                ? 'bg-primary text-primary-foreground'
                : 'text-muted-foreground hover:bg-accent hover:text-accent-foreground'
            )}
          >
            <Icon className="h-4 w-4" />
            {label}
          </Link>
        ))}
      </nav>
    </aside>
  )
}
