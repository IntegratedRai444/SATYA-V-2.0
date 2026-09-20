export default function Footer() {
  return (
    <footer className="bg-card/40 border-t border-white/5 py-4 px-6">
      <div className="flex flex-col sm:flex-row justify-between items-center text-xs text-muted-foreground">
        <div>
          &copy; {new Date().getFullYear()} SatyaAI • Advanced Synthetic Authentication & Forensic Intelligence
        </div>
        <div className="mt-2 sm:mt-0 flex items-center space-x-4">
          <span className="inline-flex items-center gap-1.5 text-emerald-400">
            <span className="w-1.5 h-1.5 rounded-full bg-emerald-400 animate-pulse"></span>
            System Operational
          </span>
        </div>
      </div>
    </footer>
  );
}
