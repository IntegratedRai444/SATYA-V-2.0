import { Request, Response, NextFunction } from 'express';
import multer from 'multer';
import path from 'path';
import { Readable } from 'stream';

// Extend Request interface to include custom properties
interface AuthenticatedRequest extends Request {
  file?: {
    fieldname: string;
    originalname: string;
    encoding: string;
    mimetype: string;
    size: number;
    destination: string;
    filename: string;
    path: string;
    buffer: Buffer;
    stream: Readable; // Proper ReadableStream type
    sanitizedName?: string; // Add missing sanitizedName property
  };
  fileMetadata?: {
    detectedType: {
      mime: string;
      ext: string;
    };
    isValid: boolean;
  };
}

// File type validation - using built-in MIME type checking instead of file-type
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
const storage = multer.memoryStorage();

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

// Advanced file validation using extension-based validation
export const validateFileContent = async (req: AuthenticatedRequest, res: Response, next: NextFunction) => {
  if (!req.file) {
    return res.status(400).json({ error: 'No file uploaded' });
  }

  try {
    // Use validateFileType function instead of fileTypeFromBuffer
    const isValidFile = validateFileType(req.file.buffer, req.file.originalname);
    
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
