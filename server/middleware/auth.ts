export type AuthUser = {
  id: string;
  email: string;
  role: string;
  email_verified: boolean;
  user_metadata?: Record<string, unknown>;
};

import { Request, Response, NextFunction } from 'express';
import jwt from 'jsonwebtoken';
import { createClient } from '@supabase/supabase-js';

// JWT Authentication Middleware
export const authenticateToken = (req: Request, res: Response, next: NextFunction) => {
  const authHeader = req.headers['authorization'];
  const token = authHeader && authHeader.split(' ')[1];

  if (!token) {
    return res.status(401).json({ error: 'Access token required' });
  }

  // FIXED: Use different JWT verification approach to avoid TypeScript issues
  try {
    const decoded = jwt.verify(token, process.env.JWT_SECRET!) as any;
    req.user = decoded;
    next();
  } catch (err) {
    return res.status(403).json({ error: 'Invalid or expired token' });
  }
};

// Supabase Authentication
export const supabaseAuth = async (req: Request, res: Response, next: NextFunction) => {
  const authHeader = req.headers['authorization'];
  const token = authHeader && authHeader.split(' ')[1];

  if (!token) {
    return res.status(401).json({ error: 'Access token required' });
  }

  try {
    const supabase = createClient(
      process.env.SUPABASE_URL!,
      process.env.SUPABASE_ANON_KEY!
    );

    const { data: { user }, error } = await supabase.auth.getUser(token);

    if (error || !user) {
      return res.status(403).json({ error: 'Invalid or expired token' });
    }

    // FIXED: Convert Supabase User to AuthUser format
    const authUser: AuthUser = {
      id: user.id,
      email: user.email || '',
      role: user.user_metadata?.role as string || 'user',
      email_verified: !!user.email_confirmed_at,
      user_metadata: user.user_metadata || {}
    };

    req.user = authUser;
    next();
  } catch (error) {
    return res.status(500).json({ error: 'Authentication failed' });
  }
};

export default {
  authenticateToken,
  supabaseAuth
};
