import React from 'react';
import {
  LayoutDashboard,
  Stethoscope,
  Users,
  FlaskConical,
  BookOpen,
  FileCode2,
  ShieldCheck
} from 'lucide-react';

interface SidebarProps {
  activeTab: string;
  setActiveTab: (tab: string) => void;
  pendingAlertsCount?: number;
}

export const Sidebar: React.FC<SidebarProps> = ({ activeTab, setActiveTab, pendingAlertsCount = 2 }) => {
  const navItems = [
    {
      id: 'dashboard',
      label: 'Doctor Dashboard',
      icon: LayoutDashboard,
      badge: null
    },
    {
      id: 'assessment',
      label: 'Clinical Assessment',
      icon: Stethoscope,
      badge: 'Interactive'
    },
    {
      id: 'patients',
      label: 'Patient Profiles',
      icon: Users,
      badge: pendingAlertsCount ? `${pendingAlertsCount} High Risk` : null
    },
    {
      id: 'models',
      label: 'Model Laboratory',
      icon: FlaskConical,
      badge: '5-Fold CV'
    },
    {
      id: 'guidelines',
      label: 'Guideline Evidence',
      icon: BookOpen,
      badge: 'ACC/ESC'
    }
  ];

  return (
    <aside className="w-64 border-r border-slate-700/60 bg-slate-900/70 backdrop-blur-md flex flex-col justify-between shrink-0">
      <div className="p-4 space-y-1">
        <div className="px-3 py-2 text-[11px] font-semibold uppercase tracking-wider text-slate-400">
          Clinical Navigation
        </div>
        {navItems.map((item) => {
          const Icon = item.icon;
          const isActive = activeTab === item.id;
          return (
            <button
              key={item.id}
              onClick={() => setActiveTab(item.id)}
              className={`w-full flex items-center justify-between px-3 py-2.5 rounded-xl text-sm font-medium transition-all duration-150 ${
                isActive
                  ? 'bg-sky-500/15 text-sky-400 border border-sky-500/30 shadow-sm'
                  : 'text-slate-400 hover:text-slate-200 hover:bg-slate-800/60 border border-transparent'
              }`}
            >
              <div className="flex items-center space-x-3">
                <Icon className={`w-4 h-4 ${isActive ? 'text-sky-400' : 'text-slate-400'}`} />
                <span>{item.label}</span>
              </div>
              {item.badge && (
                <span className={`text-[10px] px-1.5 py-0.5 rounded-md font-semibold ${
                  item.badge.includes('High Risk')
                    ? 'bg-rose-500/20 text-rose-400 border border-rose-500/30'
                    : 'bg-slate-800 text-slate-400 border border-slate-700'
                }`}>
                  {item.badge}
                </span>
              )}
            </button>
          );
        })}
      </div>

      <div className="p-4 m-3 rounded-xl bg-slate-800/40 border border-slate-700/40 space-y-2">
        <div className="flex items-center space-x-2 text-xs font-semibold text-slate-300">
          <ShieldCheck className="w-4 h-4 text-emerald-400" />
          <span>HIPAA / Local Mode</span>
        </div>
        <p className="text-[11px] text-slate-400 leading-relaxed">
          Zero cloud data leakage. All clinical telemetry & ML inferences operate client/on-premise.
        </p>
      </div>
    </aside>
  );
};
