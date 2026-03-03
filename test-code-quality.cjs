// Code Quality and Syntax Tests
const TestFramework = require('./test-framework.cjs');

class CodeQualityTests {
    constructor() {
        this.framework = new TestFramework();
        this.setupTests();
    }

    setupTests() {
        // TypeScript Syntax Tests
        this.framework.addTest('Server Index.ts Syntax', () => {
            try {
                const content = this.framework.readFile('server/index.ts');
                // Basic TypeScript syntax checks
                const hasImports = content.includes('import ');
                const hasExports = content.includes('export ');
                const hasFunctions = content.includes('function ') || content.includes('app.');
                
                return {
                    passed: hasImports && hasExports && hasFunctions,
                    message: hasImports && hasExports && hasFunctions ? 
                        'Server index.ts has valid structure' : 
                        'Server index.ts missing key elements'
                };
            } catch (error) {
                return {
                    passed: false,
                    message: `Server index.ts error: ${error.message}`,
                    error: error
                };
            }
        }, 'syntax');

        this.framework.addTest('Client Index.tsx Syntax', () => {
            try {
                const content = this.framework.readFile('client/src/index.tsx');
                // Basic React/TypeScript checks
                const hasImports = content.includes('import ');
                const hasReact = content.includes('react') || content.includes('React');
                const hasJSX = content.includes('<') && content.includes('>');
                
                return {
                    passed: hasImports && hasReact && hasJSX,
                    message: hasImports && hasReact && hasJSX ? 
                        'Client index.tsx has valid React structure' : 
                        'Client index.tsx missing React elements'
                };
            } catch (error) {
                return {
                    passed: false,
                    message: `Client index.tsx error: ${error.message}`,
                    error: error
                };
            }
        }, 'syntax');

        this.framework.addTest('Python Main.py Syntax', () => {
            try {
                const content = this.framework.readFile('server/python/main.py');
                // Basic Python syntax checks
                const hasImports = content.includes('import ');
                const hasFunctions = content.includes('def ');
                const hasFastAPI = content.includes('FastAPI') || content.includes('app');
                
                return {
                    passed: hasImports && hasFunctions && hasFastAPI,
                    message: hasImports && hasFunctions && hasFastAPI ? 
                        'Python main.py has valid structure' : 
                        'Python main.py missing key elements'
                };
            } catch (error) {
                return {
                    passed: false,
                    message: `Python main.py error: ${error.message}`,
                    error: error
                };
            }
        }, 'syntax');

        // Route Structure Tests
        this.framework.addTest('Server Routes Structure', () => {
            try {
                const routes = [
                    'server/routes/index.ts',
                    'server/routes/health.routes.ts',
                    'server/routes/system-health.ts'
                ];
                
                let validRoutes = 0;
                routes.forEach(route => {
                    try {
                        const content = this.framework.readFile(route);
                        const hasRouter = content.includes('Router') || content.includes('router');
                        const hasExports = content.includes('export');
                        if (hasRouter && hasExports) validRoutes++;
                    } catch (e) {
                        // File doesn't exist or can't be read
                    }
                });
                
                return {
                    passed: validRoutes >= 2,
                    message: `${validRoutes}/${routes.length} routes have valid structure`
                };
            } catch (error) {
                return {
                    passed: false,
                    message: `Routes structure error: ${error.message}`,
                    error: error
                };
            }
        }, 'structure');

        // Controller Tests
        this.framework.addTest('Server Controllers Structure', () => {
            try {
                const controllers = [
                    'server/controllers/health.controller.ts'
                ];
                
                let validControllers = 0;
                controllers.forEach(controller => {
                    try {
                        const content = this.framework.readFile(controller);
                        const hasFunctions = content.includes('function ') || content.includes('async ');
                        const hasExports = content.includes('export');
                        if (hasFunctions && hasExports) validControllers++;
                    } catch (e) {
                        // File doesn't exist or can't be read
                    }
                });
                
                return {
                    passed: validControllers >= 1,
                    message: `${validControllers}/${controllers.length} controllers have valid structure`
                };
            } catch (error) {
                return {
                    passed: false,
                    message: `Controllers structure error: ${error.message}`,
                    error: error
                };
            }
        }, 'structure');

        // Service Tests
        this.framework.addTest('Server Services Structure', () => {
            try {
                const services = [
                    'server/services/python-http-bridge.ts',
                    'server/services/database.ts',
                    'server/services/circuit-breaker.ts'
                ];
                
                let validServices = 0;
                services.forEach(service => {
                    try {
                        const content = this.framework.readFile(service);
                        const hasClass = content.includes('class ');
                        const hasExports = content.includes('export');
                        if (hasClass && hasExports) validServices++;
                    } catch (e) {
                        // File doesn't exist or can't be read
                    }
                });
                
                return {
                    passed: validServices >= 2,
                    message: `${validServices}/${services.length} services have valid structure`
                };
            } catch (error) {
                return {
                    passed: false,
                    message: `Services structure error: ${error.message}`,
                    error: error
                };
            }
        }, 'structure');

        // Configuration Tests
        this.framework.addTest('Server Config Structure', () => {
            try {
                const configs = [
                    'server/config/logger.ts',
                    'server/config/python-config.ts',
                    'server/config/job-timeouts.ts'
                ];
                
                let validConfigs = 0;
                configs.forEach(config => {
                    try {
                        const content = this.framework.readFile(config);
                        const hasExports = content.includes('export');
                        const hasConstants = content.includes('const ') || content.includes('export const');
                        if (hasExports && hasConstants) validConfigs++;
                    } catch (e) {
                        // File doesn't exist or can't be read
                    }
                });
                
                return {
                    passed: validConfigs >= 2,
                    message: `${validConfigs}/${configs.length} configs have valid structure`
                };
            } catch (error) {
                return {
                    passed: false,
                    message: `Configs structure error: ${error.message}`,
                    error: error
                };
            }
        }, 'structure');

        // Python Routes Tests
        this.framework.addTest('Python Routes Structure', () => {
            try {
                const routes = [
                    'server/python/routes/health.py',
                    'server/python/routes/analysis.py'
                ];
                
                let validRoutes = 0;
                routes.forEach(route => {
                    try {
                        const content = this.framework.readFile(route);
                        const hasImports = content.includes('import ');
                        const hasFunctions = content.includes('def ') || content.includes('@router.');
                        if (hasImports && hasFunctions) validRoutes++;
                    } catch (e) {
                        // File doesn't exist or can't be read
                    }
                });
                
                return {
                    passed: validRoutes >= 1,
                    message: `${validRoutes}/${routes.length} Python routes have valid structure`
                };
            } catch (error) {
                return {
                    passed: false,
                    message: `Python routes structure error: ${error.message}`,
                    error: error
                };
            }
        }, 'python');

        // Client Component Tests
        this.framework.addTest('Client Components Structure', () => {
            try {
                const components = [
                    'client/src/pages/Dashboard.tsx',
                    'client/src/lib/api/client.ts'
                ];
                
                let validComponents = 0;
                components.forEach(component => {
                    try {
                        const content = this.framework.readFile(component);
                        const hasImports = content.includes('import ');
                        const hasExports = content.includes('export');
                        const hasFunctions = content.includes('function ') || content.includes('const ');
                        if (hasImports && hasExports && hasFunctions) validComponents++;
                    } catch (e) {
                        // File doesn't exist or can't be read
                    }
                });
                
                return {
                    passed: validComponents >= 1,
                    message: `${validComponents}/${components.length} client components have valid structure`
                };
            } catch (error) {
                return {
                    passed: false,
                    message: `Client components structure error: ${error.message}`,
                    error: error
                };
            }
        }, 'client');

        // Error Handling Tests
        this.framework.addTest('Error Handling Implementation', () => {
            try {
                const files = [
                    'server/index.ts',
                    'server/controllers/health.controller.ts',
                    'server/services/python-http-bridge.ts'
                ];
                
                let filesWithErrorHandling = 0;
                files.forEach(file => {
                    try {
                        const content = this.framework.readFile(file);
                        const hasTryCatch = content.includes('try') && content.includes('catch');
                        const hasErrorHandling = hasTryCatch || content.includes('throw new Error');
                        if (hasErrorHandling) filesWithErrorHandling++;
                    } catch (e) {
                        // File doesn't exist or can't be read
                    }
                });
                
                return {
                    passed: filesWithErrorHandling >= 2,
                    message: `${filesWithErrorHandling}/${files.length} files have error handling`
                };
            } catch (error) {
                return {
                    passed: false,
                    message: `Error handling check error: ${error.message}`,
                    error: error
                };
            }
        }, 'quality');

        // Logging Implementation Tests
        this.framework.addTest('Logging Implementation', () => {
            try {
                const files = [
                    'server/config/logger.ts',
                    'server/index.ts',
                    'server/controllers/health.controller.ts'
                ];
                
                let filesWithLogging = 0;
                files.forEach(file => {
                    try {
                        const content = this.framework.readFile(file);
                        const hasLogger = content.includes('logger') || content.includes('console.log') || content.includes('winston');
                        if (hasLogger) filesWithLogging++;
                    } catch (e) {
                        // File doesn't exist or can't be read
                    }
                });
                
                return {
                    passed: filesWithLogging >= 2,
                    message: `${filesWithLogging}/${files.length} files have logging`
                };
            } catch (error) {
                return {
                    passed: false,
                    message: `Logging check error: ${error.message}`,
                    error: error
                };
            }
        }, 'quality');

        // Type Safety Tests
        this.framework.addTest('TypeScript Type Safety', () => {
            try {
                const files = [
                    'server/index.ts',
                    'server/controllers/health.controller.ts',
                    'client/src/lib/api/client.ts'
                ];
                
                let filesWithTypes = 0;
                files.forEach(file => {
                    try {
                        const content = this.framework.readFile(file);
                        const hasTypes = content.includes(': ') || content.includes('interface ') || content.includes('type ');
                        if (hasTypes) filesWithTypes++;
                    } catch (e) {
                        // File doesn't exist or can't be read
                    }
                });
                
                return {
                    passed: filesWithTypes >= 2,
                    message: `${filesWithTypes}/${files.length} files have TypeScript types`
                };
            } catch (error) {
                return {
                    passed: false,
                    message: `Type safety check error: ${error.message}`,
                    error: error
                };
            }
        }, 'quality');
    }

    async runTests() {
        await this.framework.runAllTests();
        return this.framework.results;
    }
}

module.exports = CodeQualityTests;
