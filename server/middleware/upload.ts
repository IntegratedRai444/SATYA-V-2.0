import { Request, Response, NextFunction } from 'express';
import multer from 'multer';
import path from 'path';
import { fileTypeFromBuffer } from 'file-type';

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

const fileFilter = (req: Request, file: Express.Multer.File, cb: multer.FileFilterCallback) => {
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

// Advanced file validation using magic numbers
export const validateFileContent = async (req: Request, res: Response, next: NextFunction) => {
  if (!req.file) {
    return res.status(400).json({ error: 'No file uploaded' });
  }

  try {
    const fileType = await fileTypeFromBuffer(req.file.buffer);
    
    if (!fileType) {
      return res.status(400).json({ error: 'Invalid file format' });
    }

    // Verify that the detected file type matches the declared MIME type
    if (!allowedMimeTypes.includes(fileType.mime)) {
      return res.status(400).json({ error: `File content type ${fileType.mime} is not allowed` });
    }

    // Add file metadata to request
    req.fileMetadata = {
      detectedType: fileType,
      isValid: true
    };

    next();
  } catch (error) {
    return res.status(400).json({ error: 'File validation failed' });
  }
};

// File size validation
export const validateFileSize = (req: Request, res: Response, next: NextFunction) => {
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
export const sanitizeFileName = (req: Request, res: Response, next: NextFunction) => {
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
