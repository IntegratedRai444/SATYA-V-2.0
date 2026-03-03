// Comprehensive File System and Structure Tests
const TestFramework = require('./test-framework.cjs');

class FileSystemTests {
    constructor() {
        this.framework = new TestFramework();
        this.setupTests();
    }

    setupTests() {
        // Core Project Structure Tests
        this.framework.addTest('Project Root Exists', () => {
            const exists = this.framework.fileExists('');
            return {
                passed: exists,
                message: exists ? 'Project root directory exists' : 'Project root not found'
            };
        }, 'structure');

        this.framework.addTest('Package.json Exists', () => {
            const exists = this.framework.fileExists('package.json');
            return {
                passed: exists,
                message: exists ? 'package.json found' : 'package.json missing'
            };
        }, 'structure');

        this.framework.addTest('Server Directory Exists', () => {
            const exists = this.framework.fileExists('server');
            return {
                passed: exists,
                message: exists ? 'Server directory exists' : 'Server directory missing'
            };
        }, 'structure');

        this.framework.addTest('Client Directory Exists', () => {
            const exists = this.framework.fileExists('client');
            return {
                passed: exists,
                message: exists ? 'Client directory exists' : 'Client directory missing'
            };
        }, 'structure');

        // Configuration Files Tests
        this.framework.addTest('Server Package.json', () => {
            const exists = this.framework.fileExists('server/package.json');
            return {
                passed: exists,
                message: exists ? 'Server package.json exists' : 'Server package.json missing'
            };
        }, 'config');

        this.framework.addTest('Client Package.json', () => {
            const exists = this.framework.fileExists('client/package.json');
            return {
                passed: exists,
                message: exists ? 'Client package.json exists' : 'Client package.json missing'
            };
        }, 'config');

        this.framework.addTest('Environment Files', () => {
            const envExists = this.framework.fileExists('.env');
            const envExampleExists = this.framework.fileExists('.env.example');
            return {
                passed: envExampleExists,
                message: envExampleExists ? 'Environment template exists' : 'Environment template missing'
            };
        }, 'config');

        // Test HTML File
        this.framework.addTest('Advanced ML Pipeline Test HTML', () => {
            const exists = this.framework.fileExists('advanced-ml-pipeline-test.html');
            return {
                passed: exists,
                message: exists ? 'Test HTML file exists' : 'Test HTML file missing'
            };
        }, 'frontend');

        // Server Structure Tests
        this.framework.addTest('Server Routes Directory', () => {
            const exists = this.framework.fileExists('server/routes');
            return {
                passed: exists,
                message: exists ? 'Server routes directory exists' : 'Server routes directory missing'
            };
        }, 'server');

        this.framework.addTest('Server Controllers Directory', () => {
            const exists = this.framework.fileExists('server/controllers');
            return {
                passed: exists,
                message: exists ? 'Server controllers directory exists' : 'Server controllers directory missing'
            };
        }, 'server');

        this.framework.addTest('Server Services Directory', () => {
            const exists = this.framework.fileExists('server/services');
            return {
                passed: exists,
                message: exists ? 'Server services directory exists' : 'Server services directory missing'
            };
        }, 'server');

        // Python Service Tests
        this.framework.addTest('Python Service Directory', () => {
            const exists = this.framework.fileExists('server/python');
            return {
                passed: exists,
                message: exists ? 'Python service directory exists' : 'Python service directory missing'
            };
        }, 'python');

        this.framework.addTest('Python Routes', () => {
            const exists = this.framework.fileExists('server/python/routes');
            return {
                passed: exists,
                message: exists ? 'Python routes directory exists' : 'Python routes directory missing'
            };
        }, 'python');

        // Client Structure Tests
        this.framework.addTest('Client Src Directory', () => {
            const exists = this.framework.fileExists('client/src');
            return {
                passed: exists,
                message: exists ? 'Client src directory exists' : 'Client src directory missing'
            };
        }, 'client');

        this.framework.addTest('Client Public Directory', () => {
            const exists = this.framework.fileExists('client/public');
            return {
                passed: exists,
                message: exists ? 'Client public directory exists' : 'Client public directory missing'
            };
        }, 'client');

        // Key Files Tests
        this.framework.addTest('Server Index File', () => {
            const exists = this.framework.fileExists('server/index.ts');
            return {
                passed: exists,
                message: exists ? 'Server index.ts exists' : 'Server index.ts missing'
            };
        }, 'files');

        this.framework.addTest('Python Main File', () => {
            const exists = this.framework.fileExists('server/python/main.py');
            return {
                passed: exists,
                message: exists ? 'Python main.py exists' : 'Python main.py missing'
            };
        }, 'files');

        this.framework.addTest('Client Index File', () => {
            const exists = this.framework.fileExists('client/src/index.tsx');
            return {
                passed: exists,
                message: exists ? 'Client index.tsx exists' : 'Client index.tsx missing'
            };
        }, 'files');

        // Configuration Files
        this.framework.addTest('TypeScript Config', () => {
            const exists = this.framework.fileExists('tsconfig.json');
            return {
                passed: exists,
                message: exists ? 'TypeScript config exists' : 'TypeScript config missing'
            };
        }, 'config');

        this.framework.addTest('Git Ignore', () => {
            const exists = this.framework.fileExists('.gitignore');
            return {
                passed: exists,
                message: exists ? '.gitignore exists' : '.gitignore missing'
            };
        }, 'config');
    }

    async runTests() {
        await this.framework.runAllTests();
        return this.framework.results;
    }
}

module.exports = FileSystemTests;
