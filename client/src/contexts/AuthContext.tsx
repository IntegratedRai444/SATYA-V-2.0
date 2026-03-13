import React, { createContext, ReactNode, useEffect, useState } from 'react';
import { useSupabaseAuth } from '@/hooks/useSupabaseAuth';

// Re-export useSupabaseAuth as the canonical auth hook
export { useSupabaseAuth as useAuth };

interface AuthContextType {
  user: ReturnType<typeof useSupabaseAuth>['user'];
  session: ReturnType<typeof useSupabaseAuth>['session'];
  loading: ReturnType<typeof useSupabaseAuth>['loading'];
  error: ReturnType<typeof useSupabaseAuth>['error'];
  signIn: ReturnType<typeof useSupabaseAuth>['signIn'];
  signUp: ReturnType<typeof useSupabaseAuth>['signUp'];
  signOut: ReturnType<typeof useSupabaseAuth>['signOut'];
  isAuthenticated: boolean;
  authReady: boolean; // NEW: Global auth ready state
}

const AuthContext = createContext<AuthContextType | undefined>(undefined);

export { AuthContext };

interface AuthProviderProps {
  children: ReactNode;
}

export const AuthProvider: React.FC<AuthProviderProps> = ({ children }) => {
  const auth = useSupabaseAuth();
  const [authReady, setAuthReady] = useState(false);

  // Wait for auth initialization
  useEffect(() => {
    if (!auth.loading) {
      // Auth is ready once loading is complete
      setAuthReady(true);
    }
  }, [auth.loading]);
  
  const value: AuthContextType = {
    ...auth,
    isAuthenticated: !!auth.user,
    authReady, // Provide auth ready state to consumers
  };

  // Show loading state while auth is initializing
  if (!authReady) {
    return (
      <div className="flex items-center justify-center min-h-screen bg-gray-900">
        <div className="text-center">
          <div className="animate-spin rounded-full h-8 w-8 border-b-2 border-blue-500 mx-auto mb-4"></div>
          <p className="text-gray-400">Initializing authentication...</p>
        </div>
      </div>
    );
  }

  return (
    <AuthContext.Provider value={value}>
      {children}
    </AuthContext.Provider>
  );
};

export default AuthProvider;
