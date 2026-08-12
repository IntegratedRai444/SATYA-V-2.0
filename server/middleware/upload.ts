import { Request, Response, NextFunction } from 'express';
import multer from 'multer';
import path from 'path';
import { Readable } from 'stream';
import fs from 'fs';
import { logger } from '../config/logger';

type UploadFile = {
  fieldname: string;
  originalname: string;
  encoding: string;
  mimetype: string;
  size: number;
  destination: string;
  filename: string;
  path: string;
  buffer?: Buffer;
  stream?: Readable;
  sanitizedName?: string;
};

type AuthenticatedRequest = Request & {
  file?: UploadFile | null;
  fileMetadata?: {
    detectedType: {
      mime: string;
      ext: string;
    };
    isValid: boolean;
  };
};

// Ensure temp upload directory exists
const uploadDir = path.join(process.cwd(), 'uploads', 'temp');
if (!fs.existsSync(uploadDir)) {
  fs.mkdirSync(uploadDir, { recursive: true });
}

// Multer configuration for disk storage (prevents OOM on large files)
const storage = multer.diskStorage({
  destination: (req, file, cb) => {
    cb(null, uploadDir);
  },
  filename: (req, file, cb) => {
    const uniqueSuffix = Date.now() + '-' + Math.round(Math.random() * 1E9);
    const ext = path.extname(file.originalname);
    cb(null, `upload-${uniqueSuffix}${ext}`);
  }
});
const validateFileType = (buffer: Buffer, filename: string): boolean => {
  const ext = path.extname(filename).toLowerCase();
  return allowedExtensions.includes(ext);
};

// File type validation
const allowedMimeTypes = [
  'image/jpeg',
  'image/png',
  'image/gif',
  'image/webp',
  'video/mp4',
  'video/webm',
  'video/quicktime',
  'audio/mpeg',
  'audio/wav',
  'audio/ogg',
  'audio/webm'
];

const allowedExtensions = [
  '.jpg', '.jpeg', '.png', '.gif', '.webp',
  '.mp4', '.webm', '.mov',
  '.mp3', '.wav', '.ogg'
];

// Multer configuration for file uploads
const fileFilter = (req: AuthenticatedRequest, file: any, cb: multer.FileFilterCallback) => {
  // Check MIME type
  if (!allowedMimeTypes.includes(file.mimetype)) {
    cb(new Error(`File type ${file.mimetype} is not allowed`));
    return;
  }

  // Check file extension
  const ext = path.extname(file.originalname).toLowerCase();
  if (!allowedExtensions.includes(ext)) {
    cb(new Error(`File extension ${ext} is not allowed`));
    return;
  }

  cb(null, true);
};

export const upload = multer({
  storage: storage,
  fileFilter: fileFilter,
  limits: {
    fileSize: 50 * 1024 * 1024, // 50MB limit
    files: 1 // Only one file at a time
  }
});

// Helper to clean up uploaded temp files
export const cleanupTempFile = (filePath: string | undefined) => {
  if (filePath && fs.existsSync(filePath)) {
    try {
      fs.unlinkSync(filePath);
    } catch (error) {
      logger.warn(`Failed to cleanup temp file ${filePath}:`, error);
    }
  }
};

// Advanced file validation using extension-based validation
export const validateFileContent = async (req: AuthenticatedRequest, res: Response, next: NextFunction) => {
  if (!req.file) {
    return res.status(400).json({ error: 'No file uploaded' });
  }

  try {
    const fileBuffer = req.file?.buffer || (req.file?.path ? fs.readFileSync(req.file.path) : null);
    if (!fileBuffer) {
      return res.status(400).json({ error: 'No file uploaded' });
    }

    // Use validateFileType function instead of fileTypeFromBuffer
    const isValidFile = validateFileType(fileBuffer, req.file.originalname);
    
    if (!isValidFile) {
      return res.status(400).json({ error: 'Invalid file format' });
    }

    // Add file metadata to request
    req.fileMetadata = {
      detectedType: {
        mime: req.file.mimetype,
        ext: path.extname(req.file.originalname).toLowerCase()
      },
      isValid: true
    };

    next();
  } catch (error) {
    return res.status(400).json({ error: 'File validation failed' });
  }
};

// File size validation
export const validateFileSize = (req: AuthenticatedRequest, res: Response, next: NextFunction) => {
  if (!req.file) {
    return res.status(400).json({ error: 'No file uploaded' });
  }

  const maxSize = 50 * 1024 * 1024; // 50MB
  if (req.file.size > maxSize) {
    return res.status(400).json({ 
      error: 'File too large',
      maxSize: '50MB',
      receivedSize: `${Math.round(req.file.size / 1024 / 1024)}MB`
    });
  }

  next();
};

// File name sanitization
export const sanitizeFileName = (req: AuthenticatedRequest, res: Response, next: NextFunction) => {
  if (!req.file) {
    return res.status(400).json({ error: 'No file uploaded' });
  }

  // Remove potentially dangerous characters from filename
  const originalName = req.file.originalname;
  const sanitizedName = originalName
    .replace(/[^a-zA-Z0-9.-]/g, '_')
    .replace(/_{2,}/g, '_')
    .toLowerCase();

  req.file.sanitizedName = sanitizedName;
  next();
};

export default {
  upload,
  validateFileContent,
  validateFileSize,
  sanitizeFileName
};
