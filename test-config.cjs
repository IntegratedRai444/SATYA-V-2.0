// Configuration and Dependencies Tests
const TestFramework = require('./test-framework.cjs');

class ConfigTests {
    constructor() {
        this.framework = new TestFramework();
        this.setupTests();
    }

    setupTests() {
        // Package.json Content Tests
        this.framework.addTest('Root Package.json Valid JSON', () => {
            try {
                const content = this.framework.readFile('package.json');
                const parsed = JSON.parse(content);
                return {
                    passed: true,
                    message: 'Root package.json is valid JSON'
                };
            } catch (error) {
                return {
                    passed: false,
                    message: `Root package.json invalid: ${error.message}`,
                    error: error
                };
            }
        }, 'config');

        this.framework.addTest('Server Package.json Valid JSON', () => {
            try {
                const content = this.framework.readFile('server/package.json');
                const parsed = JSON.parse(content);
                return {
                    passed: true,
                    message: 'Server package.json is valid JSON'
                };
            } catch (error) {
                return {
                    passed: false,
                    message: `Server package.json invalid: ${error.message}`,
                    error: error
                };
            }
        }, 'config');

        this.framework.addTest('Client Package.json Valid JSON', () => {
            try {
                const content = this.framework.readFile('client/package.json');
                const parsed = JSON.parse(content);
                return {
                    passed: true,
                    message: 'Client package.json is valid JSON'
                };
            } catch (error) {
                return {
                    passed: false,
                    message: `Client package.json invalid: ${error.message}`,
                    error: error
                };
            }
        }, 'config');

        // Dependencies Check
        this.framework.addTest('Server Dependencies Check', () => {
            try {
                const content = this.framework.readFile('server/package.json');
                const parsed = JSON.parse(content);
                const deps = parsed.dependencies || {};
                const devDeps = parsed.devDependencies || {};
                
                const criticalDeps = ['express', 'typescript', '@types/node'];
                const missingDeps = criticalDeps.filter(dep => !deps[dep] && !devDeps[dep]);
                
                return {
                    passed: missingDeps.length === 0,
                    message: missingDeps.length === 0 ? 
                        'All critical server dependencies present' : 
                        `Missing critical dependencies: ${missingDeps.join(', ')}`
                };
            } catch (error) {
                return {
                    passed: false,
                    message: `Failed to check server dependencies: ${error.message}`,
                    error: error
                };
            }
        }, 'dependencies');

        this.framework.addTest('Client Dependencies Check', () => {
            try {
                const content = this.framework.readFile('client/package.json');
                const parsed = JSON.parse(content);
                const deps = parsed.dependencies || {};
                const devDeps = parsed.devDependencies || {};
                
                const criticalDeps = ['react', 'typescript', '@types/react'];
                const missingDeps = criticalDeps.filter(dep => !deps[dep] && !devDeps[dep]);
                
                return {
                    passed: missingDeps.length === 0,
                    message: missingDeps.length === 0 ? 
                        'All critical client dependencies present' : 
                        `Missing critical dependencies: ${missingDeps.join(', ')}`
                };
            } catch (error) {
                return {
                    passed: false,
                    message: `Failed to check client dependencies: ${error.message}`,
                    error: error
                };
            }
        }, 'dependencies');

        // TypeScript Configuration
        this.framework.addTest('TypeScript Config Valid', () => {
            try {
                const content = this.framework.readFile('tsconfig.json');
                // Basic validation - check for required properties
                const hasCompilerOptions = content.includes('"compilerOptions"');
                const hasTarget = content.includes('"target"');
                const hasModule = content.includes('"module"');
                
                return {
                    passed: hasCompilerOptions && hasTarget && hasModule,
                    message: hasCompilerOptions && hasTarget && hasModule ? 
                        'TypeScript config has required properties' : 
                        'TypeScript config missing required properties'
                };
            } catch (error) {
                return {
                    passed: false,
                    message: `TypeScript config error: ${error.message}`,
                    error: error
                };
            }
        }, 'config');

        // Environment Configuration
        this.framework.addTest('Environment Template Exists', () => {
            try {
                const content = this.framework.readFile('.env.example');
                const hasRequiredVars = content.includes('DATABASE_URL') || 
                                   content.includes('SUPABASE_URL') ||
                                   content.includes('PYTHON_SERVICE_URL');
                
                return {
                    passed: hasRequiredVars,
                    message: hasRequiredVars ? 
                        'Environment template has required variables' : 
                        'Environment template missing required variables'
                };
            } catch (error) {
                return {
                    passed: false,
                    message: `Environment template error: ${error.message}`,
                    error: error
                };
            }
        }, 'config');

        // Python Requirements
        this.framework.addTest('Python Requirements File', () => {
            try {
                const content = this.framework.readFile('server/python/requirements.txt');
                const hasFastAPI = content.includes('fastapi');
                const hasPydantic = content.includes('pydantic');
                const hasTorch = content.includes('torch');
                
                return {
                    passed: hasFastAPI && hasPydantic && hasTorch,
                    message: hasFastAPI && hasPydantic && hasTorch ? 
                        'Python requirements include critical packages' : 
                        'Python requirements missing critical packages'
                };
            } catch (error) {
                return {
                    passed: false,
                    message: `Python requirements error: ${error.message}`,
                    error: error
                };
            }
        }, 'python');

        // HTML Test File Validation
        this.framework.addTest('Test HTML Valid Structure', () => {
            try {
                const content = this.framework.readFile('advanced-ml-pipeline-test.html');
                const hasDoctype = content.includes('<!DOCTYPE html>');
                const hasHtml = content.includes('<html');
                const hasHead = content.includes('<head>');
                const hasBody = content.includes('<body>');
                const hasScript = content.includes('<script>');
                
                return {
                    passed: hasDoctype && hasHtml && hasHead && hasBody && hasScript,
                    message: hasDoctype && hasHtml && hasHead && hasBody && hasScript ? 
                        'Test HTML has valid structure' : 
                        'Test HTML missing required elements'
                };
            } catch (error) {
                return {
                    passed: false,
                    message: `Test HTML error: ${error.message}`,
                    error: error
                };
            }
        }, 'frontend');

        // JavaScript Syntax Validation
        this.framework.addTest('Test HTML JavaScript Syntax', () => {
            try {
                const content = this.framework.readFile('advanced-ml-pipeline-test.html');
                const scriptMatch = content.match(/<script>([\s\S]*?)<\/script>/);
                
                if (!scriptMatch) {
                    return {
                        passed: false,
                        message: 'No JavaScript found in HTML file'
                    };
                }
                
                const jsContent = scriptMatch[1];
                
                // Test basic syntax
                new Function(jsContent);
                
                // Check for critical functions
                const hasCheckServices = jsContent.includes('function checkServices');
                const hasRunFullPipeline = jsContent.includes('function runFullPipeline');
                const hasErrorHandling = jsContent.includes('try') && jsContent.includes('catch');
                
                return {
                    passed: hasCheckServices && hasRunFullPipeline && hasErrorHandling,
                    message: hasCheckServices && hasRunFullPipeline && hasErrorHandling ? 
                        'JavaScript syntax valid and has critical functions' : 
                        'JavaScript missing critical functions'
                };
            } catch (error) {
                return {
                    passed: false,
                    message: `JavaScript syntax error: ${error.message}`,
                    error: error
                };
            }
        }, 'frontend');

        // Security Configuration
        this.framework.addTest('Security Configurations', () => {
            try {
                const serverPackage = JSON.parse(this.framework.readFile('server/package.json'));
                const clientPackage = JSON.parse(this.framework.readFile('client/package.json'));
                
                const serverHasHelmet = serverPackage.dependencies && serverPackage.dependencies.helmet;
                const serverHasCors = serverPackage.dependencies && serverPackage.dependencies.cors;
                const clientHasRouter = clientPackage.dependencies && clientPackage.dependencies['react-router-dom'];
                
                return {
                    passed: serverHasHelmet && serverHasCors && clientHasRouter,
                    message: serverHasHelmet && serverHasCors && clientHasRouter ? 
                        'Security packages properly configured' : 
                        'Missing security packages'
                };
            } catch (error) {
                return {
                    passed: false,
                    message: `Security config error: ${error.message}`,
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

module.exports = ConfigTests;
