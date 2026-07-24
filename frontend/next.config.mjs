/** @type {import('next').NextConfig} */
// The browser only ever talks to same-origin /api/* served by Next.js route
// handlers in app/api/. Those handlers act as the BFF and forward to the
// Python service using PYTHON_API_URL (see config/env.ts). No public rewrites.
const nextConfig = {
  reactStrictMode: true,
  output: "standalone",
};

export default nextConfig;
