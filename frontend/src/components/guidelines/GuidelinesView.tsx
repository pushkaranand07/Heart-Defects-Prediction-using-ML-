import React, { useState, useEffect } from 'react';
import {
  BookOpen,
  Search,
  ExternalLink,
  ShieldCheck,
  Award,
  Sparkles
} from 'lucide-react';
import { ApiService } from '../../services/api';

export const GuidelinesView: React.FC = () => {
  const [query, setQuery] = useState('');
  const [guidelines, setGuidelines] = useState<any[]>([]);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    handleSearch('');
  }, []);

  const handleSearch = async (searchTerm: string) => {
    try {
      setLoading(true);
      const data = await ApiService.searchGuidelines(searchTerm);
      setGuidelines(data);
    } catch (err) {
      console.error('Failed to search guidelines:', err);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="p-5 rounded-2xl bg-slate-800/80 border border-slate-700/60 shadow-lg flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div className="flex items-center space-x-3">
          <div className="w-10 h-10 rounded-xl bg-sky-500/10 border border-sky-500/20 flex items-center justify-center text-sky-400">
            <BookOpen className="w-5 h-5" />
          </div>
          <div>
            <h2 className="text-lg font-bold text-white tracking-tight">Cardiology Clinical Practice Guidelines & Evidence Base</h2>
            <p className="text-xs text-slate-400">
              Direct evidence retrieval from ACC/AHA, European Society of Cardiology (ESC), and ADA Standards of Care.
            </p>
          </div>
        </div>
      </div>

      {/* Search Bar */}
      <div className="glass-panel p-4 flex items-center space-x-3">
        <Search className="w-4 h-4 text-slate-400 shrink-0" />
        <input
          type="text"
          value={query}
          onChange={(e) => {
            setQuery(e.target.value);
            handleSearch(e.target.value);
          }}
          placeholder="Search by topic, guideline, medication, or symptom (e.g. 'statin', 'st depression', 'angina', 'hypertension')..."
          className="w-full bg-transparent text-sm text-white placeholder-slate-500 focus:outline-none"
        />
        {query && (
          <button
            onClick={() => {
              setQuery('');
              handleSearch('');
            }}
            className="text-xs text-slate-400 hover:text-white"
          >
            Clear
          </button>
        )}
      </div>

      {/* Guidelines Grid */}
      <div className="space-y-4">
        {guidelines.map((g, idx) => (
          <div
            key={idx}
            className="glass-panel p-6 space-y-3 hover:border-slate-600 transition-colors"
          >
            <div className="flex flex-col sm:flex-row sm:items-start justify-between gap-2">
              <div className="space-y-1">
                <div className="flex items-center space-x-2">
                  <span className="text-[10px] font-semibold px-2 py-0.5 rounded bg-sky-500/10 text-sky-400 border border-sky-500/20">
                    {g.organization} ({g.year})
                  </span>
                  <span className="text-[10px] font-mono text-slate-400">{g.id}</span>
                </div>
                <h3 className="text-base font-bold text-white tracking-tight">{g.title}</h3>
                <p className="text-xs text-slate-400 font-medium">{g.section}</p>
              </div>

              <div className="shrink-0 flex items-center space-x-2">
                <span className="px-2.5 py-1 rounded-lg bg-emerald-500/10 text-emerald-400 border border-emerald-500/30 text-xs font-bold flex items-center space-x-1">
                  <Award className="w-3.5 h-3.5" />
                  <span>{g.evidence_grade}</span>
                </span>
                {g.url && (
                  <a
                    href={g.url}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="p-2 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-300 transition-colors"
                  >
                    <ExternalLink className="w-3.5 h-3.5" />
                  </a>
                )}
              </div>
            </div>

            <div className="p-4 rounded-xl bg-slate-900/70 border border-slate-800 text-xs text-slate-300 leading-relaxed">
              <strong className="text-white block mb-1">Guideline Recommendation:</strong>
              {g.recommendation}
            </div>

            <div className="flex flex-wrap gap-1.5 pt-1">
              {(g.topics || []).map((t: string, i: number) => (
                <span key={i} className="px-2 py-0.5 rounded-md bg-slate-800/80 text-slate-400 text-[10px] border border-slate-700/60">
                  #{t}
                </span>
              ))}
            </div>
          </div>
        ))}
      </div>
    </div>
  );
};
