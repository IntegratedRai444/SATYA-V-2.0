import { Request, Response, NextFunction } from 'express';
import { body, validationResult, param } from 'express-validator';

// Input validation middleware
export const validateRequest = (validations: any[]) => {
  return async (req: Request, res: Response, next: NextFunction) => {
    await Promise.all(validations.map(validation => validation.run(req)));
    
    const errors = validationResult(req);
    if (!errors.isEmpty()) {
      return res.status(400).json({
        error: 'Validation failed',
        details: errors.array()
      });
    }
    
    next();
  };
};

// Common validation rules
export const validateFileUpload = [
  body('file').notEmpty().withMessage('File is required'),
  body('filename').optional().isString().withMessage('Filename must be a string'),
  body('mimetype').optional().isString().withMessage('Mimetype must be a string')
];

export const validateAnalysisRequest = [
  body('fileId').isUUID().withMessage('File ID must be a valid UUID'),
  body('analysisType').isIn(['image', 'video', 'audio']).withMessage('Analysis type must be image, video, or audio')
];

export const validateUserId = [
  param('userId').isUUID().withMessage('User ID must be a valid UUID')
];

export const validateAnalysisId = [
  param('analysisId').isUUID().withMessage('Analysis ID must be a valid UUID')
];

// Sanitization middleware
export const sanitizeInput = (req: Request, res: Response, next: NextFunction) => {
  // Basic sanitization
  if (req.body) {
    Object.keys(req.body).forEach(key => {
      if (typeof req.body[key] === 'string') {
        req.body[key] = req.body[key].trim();
      }
    });
  }
  
  next();
};

export default {
  validateRequest,
  validateFileUpload,
  validateAnalysisRequest,
  validateUserId,
  validateAnalysisId,
  sanitizeInput
};
