// Security and Best Practices Tests
const TestFramework = require('./test-framework.cjs');

class SecurityTests {
    constructor() {
        this.framework = new TestFramework();
        this.setupTests();
    }

    setupTests() {
        // Environment Security Tests
        this.framework.addTest('No Hardcoded Secrets in .env.example', () => {
            try {
                const content = this.framework.readFile('.env.example');
                // Look for actual hardcoded secrets, not placeholders
                const hasRealSecrets = content.includes('sk-') || 
                                   content.includes('eyJ') || 
                                   content.includes('supabase_') && !content.includes('YOUR_') ||
                                   content.includes('mysql://') && !content.includes('USER:PASSWORD') ||
                                   content.includes('postgresql://') && !content.includes('USER:PASSWORD');
                
                return {
                    passed: !hasRealSecrets,
                    message: !hasRealSecrets ? 
                        'No hardcoded secrets found in .env.example' : 
                        '⚠️ Potential hardcoded secrets detected in .env.example'
                };
            } catch (error) {
                return {
                    passed: false,
                    message: `Environment security check error: ${error.message}`,
                    error: error
                };
            }
        }, 'security');

        // Package Security Tests
        this.framework.addTest('Security Dependencies Present', () => {
            try {
                const serverPackage = JSON.parse(this.framework.readFile('server/package.json'));
                const clientPackage = JSON.parse(this.framework.readFile('client/package.json'));
                
                const serverSecurity = serverPackage.dependencies || {};
                const clientSecurity = clientPackage.dependencies || {};
                
                const hasHelmet = serverSecurity.helmet;
                const hasCors = serverSecurity.cors;
                const hasRateLimit = serverSecurity['express-rate-limit'];
                const hasCSRF = serverSecurity.csrf || serverSecurity['csurf'];
                
                const securityScore = [hasHelmet, hasCors, hasRateLimit, hasCSRF].filter(Boolean).length;
                
                return {
                    passed: securityScore >= 2,
                    message: `Security packages: Helmet(${hasHelmet ? '✅' : '❌'}), CORS(${hasCors ? '✅' : '❌'}), RateLimit(${hasRateLimit ? '✅' : '❌'}), CSRF(${hasCSRF ? '✅' : '❌'})`
                };
            } catch (error) {
                return {
                    passed: false,
                    message: `Package security check error: ${error.message}`,
                    error: error
                };
            }
        }, 'security');

        // Input Validation Tests
        this.framework.addTest('Input Validation Implementation', () => {
            try {
                const files = [
                    'server/controllers/health.controller.ts',
                    'server/routes/health.routes.ts',
                    'server/index.ts'
                ];
                
                let filesWithValidation = 0;
                files.forEach(file => {
                    try {
                        const content = this.framework.readFile(file);
                        const hasValidation = content.includes('validate') || 
                                           content.includes('sanitize') || 
                                           content.includes('body-parser') ||
                                           content.includes('express-validator');
                        if (hasValidation) filesWithValidation++;
                    } catch (e) {
                        // File doesn't exist or can't be read
                    }
                });
                
                return {
                    passed: filesWithValidation >= 1,
                    message: `${filesWithValidation}/${files.length} files have input validation`
                };
            } catch (error) {
                return {
                    passed: false,
                    message: `Input validation check error: ${error.message}`,
                    error: error
                };
            }
        }, 'security');

        // CORS Configuration Tests
        this.framework.addTest('CORS Configuration', () => {
            try {
                const serverFiles = [
                    'server/index.ts',
                    'server/app.ts',
                    'server/config/cors.ts'
                ];
                
                let hasCORSConfig = false;
                serverFiles.forEach(file => {
                    try {
                        const content = this.framework.readFile(file);
                        if (content.includes('cors') || content.includes('CORS')) {
                            hasCORSConfig = true;
                        }
                    } catch (e) {
                        // File doesn't exist or can't be read
                    }
                });
                
                return {
                    passed: hasCORSConfig,
                    message: hasCORSConfig ? 
                        'CORS configuration found' : 
                        '⚠️ CORS configuration not found'
                };
            } catch (error) {
                return {
                    passed: false,
                    message: `CORS check error: ${error.message}`,
                    error: error
                };
            }
        }, 'security');

        // Authentication Implementation Tests
        this.framework.addTest('Authentication Implementation', () => {
            try {
                const files = [
                    'server/middleware/auth.ts',
                    'server/controllers/auth.controller.ts',
                    'server/services/auth.service.ts'
                ];
                
                let filesWithAuth = 0;
                files.forEach(file => {
                    try {
                        const content = this.framework.readFile(file);
                        const hasAuth = content.includes('jwt') || 
                                     content.includes('auth') || 
                                     content.includes('token') ||
                                     content.includes('supabase');
                        if (hasAuth) filesWithAuth++;
                    } catch (e) {
                        // File doesn't exist or can't be read
                    }
                });
                
                return {
                    passed: filesWithAuth >= 1,
                    message: `${filesWithAuth}/${files.length} files have authentication`
                };
            } catch (error) {
                return {
                    passed: false,
                    message: `Authentication check error: ${error.message}`,
                    error: error
                };
            }
        }, 'security');

        // File Upload Security Tests
        this.framework.addTest('File Upload Security', () => {
            try {
                const files = [
                    'server/routes/upload.routes.ts',
                    'server/middleware/upload.ts',
                    'server/services/file.service.ts'
                ];
                
                let filesWithUploadSecurity = 0;
                files.forEach(file => {
                    try {
                        const content = this.framework.readFile(file);
                        const hasSecurity = content.includes('multer') || 
                                         content.includes('file-type') ||
                                         content.includes('magic') ||
                                         content.includes('validate') ||
                                         content.includes('sanitize');
                        if (hasSecurity) filesWithUploadSecurity++;
                    } catch (e) {
                        // File doesn't exist or can't be read
                    }
                });
                
                return {
                    passed: filesWithUploadSecurity >= 1,
                    message: `${filesWithUploadSecurity}/${files.length} files have upload security`
                };
            } catch (error) {
                return {
                    passed: false,
                    message: `File upload security check error: ${error.message}`,
                    error: error
                };
            }
        }, 'security');

        // Error Handling Security Tests
        this.framework.addTest('Secure Error Handling', () => {
            try {
                const files = [
                    'server/index.ts',
                    'server/controllers/health.controller.ts',
                    'server/middleware/error-handler.ts'
                ];
                
                let filesWithSecureErrors = 0;
                files.forEach(file => {
                    try {
                        const content = this.framework.readFile(file);
                        const hasSecureErrors = content.includes('catch') && 
                                              (content.includes('error.message') || 
                                               content.includes('stack') ||
                                               content.includes('status'));
                        if (hasSecureErrors) filesWithSecureErrors++;
                    } catch (e) {
                        // File doesn't exist or can't be read
                    }
                });
                
                return {
                    passed: filesWithSecureErrors >= 1,
                    message: `${filesWithSecureErrors}/${files.length} files have secure error handling`
                };
            } catch (error) {
                return {
                    passed: false,
                    message: `Secure error handling check error: ${error.message}`,
                    error: error
                };
            }
        }, 'security');

        // Logging Security Tests
        this.framework.addTest('Secure Logging', () => {
            try {
                const files = [
                    'server/config/logger.ts',
                    'server/index.ts'
                ];
                
                let filesWithSecureLogging = 0;
                files.forEach(file => {
                    try {
                        const content = this.framework.readFile(file);
                        const hasSecureLogging = content.includes('redact') || 
                                                content.includes('sanitize') ||
                                                content.includes('mask') ||
                                                content.includes('secret');
                        if (hasSecureLogging) filesWithSecureLogging++;
                    } catch (e) {
                        // File doesn't exist or can't be read
                    }
                });
                
                return {
                    passed: filesWithSecureLogging >= 1,
                    message: `${filesWithSecureLogging}/${files.length} files have secure logging`
                };
            } catch (error) {
                return {
                    passed: false,
                    message: `Secure logging check error: ${error.message}`,
                    error: error
                };
            }
        }, 'security');

        // Best Practices Tests
        this.framework.addTest('Code Best Practices', () => {
            try {
                const files = [
                    'server/index.ts',
                    'client/src/lib/api/client.ts',
                    'server/services/python-http-bridge.ts'
                ];
                
                let filesWithBestPractices = 0;
                files.forEach(file => {
                    try {
                        const content = this.framework.readFile(file);
                        const hasBestPractices = 
                            (content.includes('async') && content.includes('await')) ||
                            content.includes('try') && content.includes('catch') ||
                            content.includes('interface') ||
                            content.includes('export');
                        if (hasBestPractices) filesWithBestPractices++;
                    } catch (e) {
                        // File doesn't exist or can't be read
                    }
                });
                
                return {
                    passed: filesWithBestPractices >= 2,
                    message: `${filesWithBestPractices}/${files.length} files follow best practices`
                };
            } catch (error) {
                return {
                    passed: false,
                    message: `Best practices check error: ${error.message}`,
                    error: error
                };
            }
        }, 'quality');

        // Documentation Tests
        this.framework.addTest('Documentation Quality', () => {
            try {
                const files = [
                    'README.md',
                    'server/README.md',
                    'client/README.md'
                ];
                
                let filesWithDocs = 0;
                files.forEach(file => {
                    try {
                        const content = this.framework.readFile(file);
                        const hasDocs = content.length > 100 && 
                                     (content.includes('#') || content.includes('##'));
                        if (hasDocs) filesWithDocs++;
                    } catch (e) {
                        // File doesn't exist or can't be read
                    }
                });
                
                return {
                    passed: filesWithDocs >= 1,
                    message: `${filesWithDocs}/${files.length} documentation files exist`
                };
            } catch (error) {
                return {
                    passed: false,
                    message: `Documentation check error: ${error.message}`,
                    error: error
                };
            }
        }, 'quality');

        // Git Security Tests
        this.framework.addTest('Git Security Configuration', () => {
            try {
                const gitignore = this.framework.readFile('.gitignore');
                const hasNodeModules = gitignore.includes('node_modules');
                const hasEnv = gitignore.includes('.env');
                const hasDS_Store = gitignore.includes('.DS_Store');
                const hasLogs = gitignore.includes('logs') || gitignore.includes('*.log');
                
                const securityScore = [hasNodeModules, hasEnv, hasDS_Store, hasLogs].filter(Boolean).length;
                
                return {
                    passed: securityScore >= 3,
                    message: `Gitignore security: node_modules(${hasNodeModules ? '✅' : '❌'}), .env(${hasEnv ? '✅' : '❌'}), .DS_Store(${hasDS_Store ? '✅' : '❌'}), logs(${hasLogs ? '✅' : '❌'})`
                };
            } catch (error) {
                return {
                    passed: false,
                    message: `Git security check error: ${error.message}`,
                    error: error
                };
            }
        }, 'security');
    }

    async runTests() {
        await this.framework.runAllTests();
        return this.framework.results;
    }
}

module.exports = SecurityTests;
