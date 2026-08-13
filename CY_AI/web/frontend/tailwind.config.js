/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,jsx}'],
  theme: {
    extend: {
      colors: {
        void:   '#030712',
        panel:  '#0d1424',
        border: '#1a2a4a',
        cyan:   { 400: '#22d3ee', 500: '#06b6d4' },
        violet: { 400: '#a78bfa', 500: '#8b5cf6' },
      },
      fontFamily: {
        mono:    ['"JetBrains Mono"', 'monospace'],
        display: ['"Space Grotesk"', 'sans-serif'],
      }
    }
  },
  plugins: []
}
