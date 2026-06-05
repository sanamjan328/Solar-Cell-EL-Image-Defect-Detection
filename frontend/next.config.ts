import type { NextConfig } from 'next'

const nextConfig: NextConfig = {
  output: 'standalone',
  async rewrites() {
    return [
      {
        source: '/static/:path*',
        destination: `${process.env.API_URL ?? 'http://127.0.0.1:8000'}/static/:path*`,
      },
    ]
  },
}

export default nextConfig
