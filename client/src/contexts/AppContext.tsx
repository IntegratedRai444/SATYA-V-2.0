import React, { createContext, useContext, useReducer, useEffect } from 'react';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { ReactQueryDevtools } from '@tanstack/react-query-devtools';

type AppState = {
  theme: 'light' | 'dark' | 'system';
  isOnline: boolean;
  isKeyboardUser: boolean;
  notifications: Notification[];
  notificationSettings: {
    email: boolean;
    push: boolean;
    sound: boolean;
  };
  userPreferences: {
    language: string;
    timezone: string;
    dateFormat: string;
    timeFormat: '12h' | '24h';
  };
};

type Action =
  | { type: 'SET_THEME'; payload: 'light' | 'dark' | 'system' }
  | { type: 'SET_ONLINE_STATUS'; payload: boolean }
  | { type: 'SET_KEYBOARD_USER'; payload: boolean }
  | { type: 'ADD_NOTIFICATION'; payload: Notification }
  | { type: 'REMOVE_NOTIFICATION'; payload: string }
  | { type: 'UPDATE_NOTIFICATION_SETTINGS'; payload: Partial<AppState['notificationSettings']> }
  | { type: 'UPDATE_USER_PREFERENCES'; payload: Partial<AppState['userPreferences']> };

type Notification = {
  id: string;
  message: string;
  type: 'success' | 'error' | 'info' | 'warning';
  duration?: number;
};

// Safe localStorage access helper
const getLocalStorageItem = (key: string, defaultValue: string): string => {
  try {
    return localStorage.getItem(key) || defaultValue;
  } catch (e) {
    return defaultValue;
  }
};

const getLocalStorageBoolean = (key: string, defaultValue: boolean): boolean => {
  try {
    const value = localStorage.getItem(key);
    return value !== null ? value !== 'false' : defaultValue;
  } catch (e) {
    return defaultValue;
  }
};

const initialState: AppState = {
  theme: 'system', // Will be updated in useEffect
  isOnline: navigator.onLine,
  isKeyboardUser: false,
  notifications: [],
  notificationSettings: {
    email: true, // Will be updated in useEffect
    push: true, // Will be updated in useEffect
    sound: true, // Will be updated in useEffect
  },
  userPreferences: {
    language: 'en-US', // Will be updated in useEffect
    timezone: Intl.DateTimeFormat().resolvedOptions().timeZone,
    dateFormat: 'yyyy-MM-dd', // Will be updated in useEffect
    timeFormat: '24h', // Will be updated in useEffect
  },
};

const AppContext = createContext<{
  state: AppState;
  dispatch: React.Dispatch<Action>;
} | null>(null);

function appReducer(state: AppState, action: Action): AppState {
  switch (action.type) {
    case 'SET_THEME':
      localStorage.setItem('theme', action.payload);
      return { ...state, theme: action.payload };
    case 'SET_ONLINE_STATUS':
      return { ...state, isOnline: action.payload };
    case 'SET_KEYBOARD_USER':
      return { ...state, isKeyboardUser: action.payload };
    case 'ADD_NOTIFICATION':
      return { ...state, notifications: [...state.notifications, action.payload] };
    case 'REMOVE_NOTIFICATION':
      return {
        ...state,
        notifications: state.notifications.filter(n => n.id !== action.payload),
      };
    case 'UPDATE_NOTIFICATION_SETTINGS':
      const newNotificationSettings = { ...state.notificationSettings, ...action.payload };
      Object.entries(action.payload).forEach(([key, value]) => {
        localStorage.setItem(`notification_${key}`, String(value));
      });
      return { ...state, notificationSettings: newNotificationSettings };
    case 'UPDATE_USER_PREFERENCES':
      const newUserPreferences = { ...state.userPreferences, ...action.payload };
      Object.entries(action.payload).forEach(([key, value]) => {
        localStorage.setItem(key, String(value));
      });
      return { ...state, userPreferences: newUserPreferences };
    default:
      return state;
  }
}

export function AppProvider({ children }: { children: React.ReactNode }) {
  const [state, dispatch] = useReducer(appReducer, initialState);
  const queryClient = new QueryClient({
    defaultOptions: {
      queries: {
        staleTime: 5 * 60 * 1000, // 5 minutes
        gcTime: 30 * 60 * 1000, // 30 minutes
        refetchOnWindowFocus: false,
        retry: 1,
      },
    },
  });

  // Load localStorage values after mount (prevents freeze)
  useEffect(() => {
    // Load theme
    const savedTheme = getLocalStorageItem('theme', 'system');
    if (savedTheme && ['light', 'dark', 'system'].includes(savedTheme)) {
      dispatch({ type: 'SET_THEME', payload: savedTheme as AppState['theme'] });
    }

    // Load notification settings
    dispatch({
      type: 'UPDATE_NOTIFICATION_SETTINGS',
      payload: {
        email: getLocalStorageBoolean('notification_email', true),
        push: getLocalStorageBoolean('notification_push', true),
        sound: getLocalStorageBoolean('notification_sound', true),
      }
    });

    // Load user preferences
    dispatch({
      type: 'UPDATE_USER_PREFERENCES',
      payload: {
        language: getLocalStorageItem('language', 'en-US'),
        timezone: getLocalStorageItem('timezone', Intl.DateTimeFormat().resolvedOptions().timeZone),
        dateFormat: getLocalStorageItem('dateFormat', 'yyyy-MM-dd'),
        timeFormat: getLocalStorageItem('timeFormat', '24h') as '12h' | '24h',
      }
    });
  }, []);

  // Handle online/offline status
  useEffect(() => {
    const handleOnline = () => dispatch({ type: 'SET_ONLINE_STATUS', payload: true });
    const handleOffline = () => dispatch({ type: 'SET_ONLINE_STATUS', payload: false });

    window.addEventListener('online', handleOnline);
    window.addEventListener('offline', handleOffline);

    // Detect keyboard users for better accessibility
    const handleFirstTab = (e: KeyboardEvent) => {
      if (e.key === 'Tab') {
        document.body.classList.add('keyboard-user');
        dispatch({ type: 'SET_KEYBOARD_USER', payload: true });
        window.removeEventListener('keydown', handleFirstTab);
      }
    };

    window.addEventListener('keydown', handleFirstTab);

    return () => {
      window.removeEventListener('online', handleOnline);
      window.removeEventListener('offline', handleOffline);
      window.removeEventListener('keydown', handleFirstTab);
    };
  }, []);

  // Apply theme and preferences
  useEffect(() => {
    const root = window.document.documentElement;
    root.classList.remove('light', 'dark');

    if (state.theme === 'system') {
      const isDark = window.matchMedia('(prefers-color-scheme: dark)').matches;
      root.classList.add(isDark ? 'dark' : 'light');
    } else {
      root.classList.add(state.theme);
    }
  }, [state.theme, state.userPreferences]);

  return (
    <AppContext.Provider value={{ state, dispatch }}>
      <QueryClientProvider client={queryClient}>
        {children}
        {/* DevTools only in development */}
        {process.env.NODE_ENV === 'development' && (
          <ReactQueryDevtools initialIsOpen={false} />
        )}
      </QueryClientProvider>
    </AppContext.Provider>
  );
}

export function useAppContext() {
  const context = useContext(AppContext);
  if (!context) {
    throw new Error('useAppContext must be used within an AppProvider');
  }
  return context;
}
