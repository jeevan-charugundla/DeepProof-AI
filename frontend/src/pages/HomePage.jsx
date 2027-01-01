import { ShieldCheck } from 'lucide-react'

function HomePage() {
  return (
    <div className="min-h-screen bg-charcoal-950">
      <main className="mx-auto flex min-h-screen max-w-4xl flex-col items-center justify-center px-6 text-center">
        <div className="mb-6 flex h-16 w-16 items-center justify-center rounded-2xl border border-accent-500/30 bg-navy-900 text-accent-400">
          <ShieldCheck size={32} strokeWidth={1.8} aria-hidden="true" />
        </div>
        <p className="mb-2 text-sm font-semibold tracking-[0.2em] text-accent-400 uppercase">
          Media forensics
        </p>
        <h1 className="text-4xl font-semibold tracking-tight text-white sm:text-5xl">
          DeepProof AI
        </h1>
        <p className="mt-4 max-w-xl text-base leading-7 text-slate-400">
          Frontend scaffold is ready. The upload, results and history sections
          will be added in the next tasks.
        </p>
        <p className="mt-10 text-xs text-slate-500">
          Model predictions are probabilistic and do not prove authenticity.
        </p>
      </main>
    </div>
  )
}

export default HomePage
