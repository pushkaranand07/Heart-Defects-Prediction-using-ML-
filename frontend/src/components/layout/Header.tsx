import React from 'react';
import { Heart, ShieldAlert, Activity, User, Bell } from 'lucide-react';

interface HeaderProps {
  activeTab: string;
}

export const Header: React.FC<HeaderProps> = ({ activeTab }) => {
  return (
    <header className="h-16 border-b border-slate-700/60 bg-slate-900/90 backdrop-blur-md px-6 flex items-center justify-between sticky top-0 z-30">
      <div className="flex items-center space-x-3">
        <div className="w-10 h-10 rounded-xl bg-gradient-to-tr from-rose-600 to-sky-500 flex items-center justify-center shadow-lg shadow-rose-500/20">
          <Heart className="w-5 h-5 text-white animate-pulse" />
        </div>
        <div>
          <div className="flex items-center space-x-2">
            <h1 className="font-bold text-lg text-white tracking-tight">HeartGuard</h1>
            <span className="px-2 py-0.5 text-[10px] font-semibold bg-sky-500/10 text-sky-400 border border-sky-500/20 rounded-full">
              CDSP v2.0
            </span>
          </div>
          <p className="text-xs text-slate-400 hidden sm:block">AI-Powered Clinical Decision Support Platform</p>
        </div>
      </div>

      <div className="flex items-center space-x-4">
        {/* Real-time System Status */}
        <div className="hidden md:flex items-center space-x-2 px-3 py-1.5 rounded-lg bg-slate-800/80 border border-slate-700/50 text-xs">
          <span className="w-2 h-2 rounded-full bg-emerald-500 animate-pulse"></span>
          <span className="text-slate-300 font-medium">Model Calibration: Active (Brier: 0.108)</span>
        </div>

        {/* Doctor Identity */}
        <div className="flex items-center space-x-3 pl-3 border-l border-slate-800">
          <div className="w-9 h-9 rounded-full bg-gradient-to-br from-sky-600 to-indigo-600 flex items-center justify-center text-white font-semibold text-sm shadow-md">
            DS
          </div>
          <div className="text-left hidden sm:block">
            <div className="text-xs font-semibold text-white">Dr. Sharma, MD</div>
            <div className="text-[10px] text-sky-400 font-medium">Cardiology Triage</div>
          </div>
        </div>
      </div>
    </header>
  );
};
