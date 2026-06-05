import { NextRequest, NextResponse } from 'next/server'

const API_URL = process.env.API_URL ?? 'http://127.0.0.1:8000'

async function proxy(req: NextRequest) {
  const url = req.nextUrl.pathname.replace(/^\/api/, '') + req.nextUrl.search
  const target = `${API_URL}/api${url}`

  const headers = new Headers(req.headers)
  headers.delete('host')

  try {
    const res = await fetch(target, {
      method: req.method,
      headers,
      body: ['GET', 'HEAD'].includes(req.method) ? undefined : req.body,
      duplex: 'half',
    } as RequestInit)

    return new NextResponse(res.body, {
      status: res.status,
      headers: res.headers,
    })
  } catch (error) {
    const message = error instanceof Error ? error.message : 'Unknown proxy error'
    return NextResponse.json(
      {
        detail: `Backend unavailable while requesting ${url}. ${message}`,
      },
      { status: 503 }
    )
  }
}

export const GET = proxy
export const POST = proxy
export const PUT = proxy
export const DELETE = proxy
export const PATCH = proxy
