import React from 'react';
import { cn } from '@/lib/utils';

export const Skeleton = ({ className = '', ...props }: React.HTMLAttributes<HTMLDivElement>) => (
  <div
    className={cn('animate-pulse bg-muted rounded-md', className)}
    {...props}
  />
);

export const SkeletonText = ({ lines = 1, className = '' }: { lines?: number; className?: string }) => (
  <div className={cn('space-y-2', className)}>
    {Array.from({ length: lines }).map((_, i) => (
      <Skeleton key={i} className="h-4 w-full" />
    ))}
  </div>
);

export const SkeletonCard = ({ className = '' }: { className?: string }) => (
  <div className={cn('bg-card border border-border rounded-xl p-6 transition-all duration-200', className)}>
    <div className="space-y-3">
      <Skeleton className="h-5 w-1/3" />
      <Skeleton className="h-8 w-1/4" />
      <Skeleton className="h-4 w-1/2" />
    </div>
  </div>
);

export const ChartSkeleton = () => (
  <div className="bg-card border border-border rounded-xl p-6 h-80 animate-fade-in">
    <div className="flex justify-between items-center mb-6">
      <Skeleton className="h-6 w-40" />
      <Skeleton className="h-4 w-32" />
    </div>
    <div className="h-full w-full flex items-end space-x-2">
      {Array.from({ length: 6 }).map((_, i) => (
        <div key={i} className="flex-1 flex flex-col items-center">
          <Skeleton className="w-full mb-2" style={{ height: `${Math.random() * 80 + 20}%` }} />
          <Skeleton className="h-4 w-8" />
        </div>
      ))}
    </div>
  </div>
);

export const ActivityItemSkeleton = () => (
  <div className="p-4 hover:bg-muted/50 transition-colors rounded-lg">
    <div className="flex items-center justify-between">
      <div className="flex items-center space-x-3">
        <Skeleton className="h-10 w-10 rounded-full" />
        <div className="space-y-1.5">
          <Skeleton className="h-4 w-32" />
          <Skeleton className="h-3 w-24" />
        </div>
      </div>
      <Skeleton className="h-4 w-20" />
    </div>
  </div>
);

export const TableRowSkeleton = ({ columns = 4 }: { columns?: number }) => (
  <div className="grid gap-4" style={{ gridTemplateColumns: `repeat(${columns}, 1fr)` }}>
    {Array.from({ length: columns }).map((_, i) => (
      <Skeleton key={i} className="h-4 w-full" />
    ))}
  </div>
);

export const TableSkeleton = ({ rows = 5, columns = 4 }: { rows?: number; columns?: number }) => (
  <div className="space-y-3">
    <TableRowSkeleton columns={columns} />
    {Array.from({ length: rows }).map((_, i) => (
      <TableRowSkeleton key={i} columns={columns} />
    ))}
  </div>
);

export const ModalSkeleton = () => (
  <div className="bg-card border border-border rounded-2xl p-6 animate-scale-in">
    <div className="space-y-4">
      <Skeleton className="h-6 w-1/3" />
      <Skeleton className="h-4 w-full" />
      <Skeleton className="h-4 w-2/3" />
      <div className="flex justify-end gap-3 pt-4">
        <Skeleton className="h-10 w-24" />
        <Skeleton className="h-10 w-24" />
      </div>
    </div>
  </div>
);

export const EmptyState = ({
  title,
  description,
  icon: Icon,
  action,
  className = ''
}: {
  title: string;
  description: string;
  icon: React.ComponentType<{ className?: string }>;
  action?: React.ReactNode;
  className?: string;
}) => (
  <div className={cn('text-center py-16 px-6', className)}>
    <div className="mx-auto flex items-center justify-center h-16 w-16 rounded-full bg-muted mb-6 animate-fade-in">
      <Icon className="h-8 w-8 text-muted-foreground" />
    </div>
    <h3 className="text-lg font-semibold text-foreground mb-2">{title}</h3>
    <p className="text-muted-foreground max-w-sm mx-auto mb-6">{description}</p>
    {action && <div className="flex justify-center">{action}</div>}
  </div>
);

export const LoadingOverlay = ({ className = '', isLoading = true }: { className?: string; isLoading?: boolean }) => (
  isLoading && (
    <div className={cn('fixed inset-0 bg-background/80 backdrop-blur-sm flex items-center justify-center z-50 animate-fade-in', className)}>
      <div className="flex flex-col items-center gap-4 p-6 bg-card border border-border rounded-2xl shadow-card animate-scale-in">
        <div className="h-12 w-12 animate-spin rounded-full border-4 border-primary border-t-transparent" />
        <p className="text-sm text-muted-foreground">Loading...</p>
      </div>
    </div>
  )
);
