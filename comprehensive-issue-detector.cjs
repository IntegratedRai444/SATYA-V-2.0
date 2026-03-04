// Comprehensive Issue Detection Analysis
const fs = require('fs');
const path = require('path');

class ComprehensiveIssueDetector {
    constructor() {
        this.rootPath = 'E:/SATYA-V-2.0';
        this.issues = [];
        this.categories = {
            syntax: [],
            imports: [],
            dependencies: [],
            configuration: [],
            security: [],
            performance: [],
            errors: [],
            warnings: [],
            critical: []
        };
    }

    async performComprehensiveAnalysis() {
        console.log('🔍 STARTING COMPREHENSIVE ISSUE DETECTION');
        console.log('=' .repeat(120));
        console.log('📅 Analysis Date:', new Date().toISOString());
        console.log('🎯 Objective: Find all types of issues in the codebase');
        console.log('=' .repeat(120));

        try {
            await this.checkSyntaxErrors();
            await this.checkImportIssues();
            await this.checkDependencyIssues();
            await this.checkConfigurationIssues();
            await this.checkSecurityIssues();
            await this.checkPerformanceIssues();
            await this.checkRuntimeErrors();
            await this.checkForCommonProblems();
            await this.generateIssueReport();
            
            return {
                issues: this.issues,
                categories: this.categories,
                summary: this.generateSummary()
            };
        } catch (error) {
            console.error('💥 Comprehensive issue detection failed:', error.message);
            return { error: error.message };
        }
    }

    async checkSyntaxErrors() {
        console.log('\n🔍 CHECKING SYNTAX ERRORS...');
        
        const files = this.getAllFiles(this.rootPath, ['.js', '.ts', '.jsx', '.tsx', '.py', '.json']);
        
        for (const file of files) {
            try {
                const content = fs.readFileSync(file, 'utf8');
                const ext = path.extname(file);
                
                // Check for common syntax issues
                if (ext === '.js' || ext === '.ts' || ext === '.jsx' || ext === '.tsx') {
                    this.checkJavaScriptSyntax(file, content);
                } else if (ext === '.py') {
                    this.checkPythonSyntax(file, content);
                } else if (ext === '.json') {
                    this.checkJSONSyntax(file, content);
                }
            } catch (error) {
                this.addIssue('syntax', file, `File read error: ${error.message}`, 'high');
            }
        }
    }

    checkJavaScriptSyntax(file, content) {
        // Check for unclosed brackets
        const openBraces = (content.match(/\{/g) || []).length;
        const closeBraces = (content.match(/\}/g) || []).length;
        if (openBraces !== closeBraces) {
            this.addIssue('syntax', file, 'Unmatched braces', 'high');
        }

        const openParens = (content.match(/\(/g) || []).length;
        const closeParens = (content.match(/\)/g) || []).length;
        if (openParens !== closeParens) {
            this.addIssue('syntax', file, 'Unmatched parentheses', 'high');
        }

        // Check for missing semicolons (common issue)
        const lines = content.split('\n');
        lines.forEach((line, index) => {
            const trimmed = line.trim();
            if (trimmed && !trimmed.endsWith(';') && !trimmed.endsWith('{') && !trimmed.endsWith('}') && 
                !trimmed.includes('//') && !trimmed.includes('if ') && !trimmed.includes('for ') && 
                !trimmed.includes('while ') && !trimmed.includes('function ') && 
                !trimmed.includes('=>') && !trimmed.includes('import ') && !trimmed.includes('export ')) {
                this.addIssue('syntax', file, `Possible missing semicolon at line ${index + 1}`, 'medium');
            }
        });

        // Check for undefined variables
        const undefinedVars = content.match(/\bundefined\b/g);
        if (undefinedVars && undefinedVars.length > 0) {
            this.addIssue('syntax', file, 'Potential undefined variable usage', 'medium');
        }
    }

    checkPythonSyntax(file, content) {
        // Check for common Python syntax issues
        const lines = content.split('\n');
        let indentLevel = 0;
        
        lines.forEach((line, index) => {
            const trimmed = line.trim();
            const currentIndent = line.length - line.trimLeft().length;
            
            // Check for indentation issues
            if (trimmed.endsWith(':') && currentIndent % 4 !== 0) {
                this.addIssue('syntax', file, `Indentation issue at line ${index + 1}`, 'high');
            }
            
            // Check for undefined variables
            if (trimmed.includes('undefined') && !trimmed.includes('#')) {
                this.addIssue('syntax', file, `JavaScript 'undefined' in Python file at line ${index + 1}`, 'high');
            }
        });

        // Check for missing imports
        if (content.includes('torch.') && !content.includes('import torch')) {
            this.addIssue('syntax', file, 'Using torch without import', 'high');
        }
        
        if (content.includes('np.') && !content.includes('import numpy')) {
            this.addIssue('syntax', file, 'Using numpy without import', 'high');
        }
    }

    checkJSONSyntax(file, content) {
        try {
            JSON.parse(content);
        } catch (error) {
            this.addIssue('syntax', file, `JSON syntax error: ${error.message}`, 'high');
        }
    }

    async checkImportIssues() {
        console.log('\n🔍 CHECKING IMPORT ISSUES...');
        
        const files = this.getAllFiles(this.rootPath, ['.js', '.ts', '.jsx', '.tsx', '.py']);
        
        for (const file of files) {
            try {
                const content = fs.readFileSync(file, 'utf8');
                const ext = path.extname(file);
                
                if (ext === '.js' || ext === '.ts' || ext === '.jsx' || ext === '.tsx') {
                    this.checkJavaScriptImports(file, content);
                } else if (ext === '.py') {
                    this.checkPythonImports(file, content);
                }
            } catch (error) {
                this.addIssue('imports', file, `Import analysis error: ${error.message}`, 'medium');
            }
        }
    }

    checkJavaScriptImports(file, content) {
        // Check for missing imports
        const imports = content.match(/import.*from\s+['"]([^'"]+)['"]/g) || [];
        
        imports.forEach(imp => {
            const match = imp.match(/from\s+['"]([^'"]+)['"]/);
            if (match) {
                const importPath = match[1];
                
                // Check for relative imports that might not exist
                if (importPath.startsWith('./') || importPath.startsWith('../')) {
                    const fullPath = path.resolve(path.dirname(file), importPath);
                    if (!fs.existsSync(fullPath) && !fs.existsSync(fullPath + '.js') && 
                        !fs.existsSync(fullPath + '.ts') && !fs.existsSync(fullPath + '.jsx') && 
                        !fs.existsSync(fullPath + '.tsx')) {
                        this.addIssue('imports', file, `Import path not found: ${importPath}`, 'high');
                    }
                }
            }
        });

        // Check for unused imports
        const importNames = [];
        content.replace(/import\s+{([^}]+)}\s+from/g, (match, names) => {
            importNames.push(...names.split(',').map(n => n.trim()));
            return match;
        });

        importNames.forEach(name => {
            if (!content.includes(name + '.') && !content.includes(' ' + name + ' ') && 
                !content.includes('(' + name + ')') && !content.includes('{' + name + '}')) {
                this.addIssue('imports', file, `Unused import: ${name}`, 'low');
            }
        });
    }

    checkPythonImports(file, content) {
        // Check for missing Python imports
        const imports = content.match(/(?:from\s+(\S+)\s+)?import\s+(.+)/g) || [];
        
        imports.forEach(imp => {
            // Check for common import issues
            if (imp.includes('torch.') && !content.includes('import torch')) {
                this.addIssue('imports', file, 'Using torch without proper import', 'high');
            }
            
            if (imp.includes('cv2.') && !content.includes('import cv2')) {
                this.addIssue('imports', file, 'Using cv2 without import', 'high');
            }
        });

        // Check for circular imports (basic detection)
        const fileName = path.basename(file, '.py');
        if (content.includes(`from ${fileName} import`)) {
            this.addIssue('imports', file, 'Potential circular import', 'medium');
        }
    }

    async checkDependencyIssues() {
        console.log('\n🔍 CHECKING DEPENDENCY ISSUES...');
        
        // Check package.json files
        const packageFiles = this.getAllFiles(this.rootPath, ['package.json']);
        
        for (const file of packageFiles) {
            try {
                const content = fs.readFileSync(file, 'utf8');
                const packageJson = JSON.parse(content);
                
                this.checkPackageDependencies(file, packageJson);
            } catch (error) {
                this.addIssue('dependencies', file, `Package.json parse error: ${error.message}`, 'high');
            }
        }

        // Check requirements.txt files
        const requirementsFiles = this.getAllFiles(this.rootPath, ['requirements.txt']);
        
        for (const file of requirementsFiles) {
            try {
                const content = fs.readFileSync(file, 'utf8');
                this.checkPythonRequirements(file, content);
            } catch (error) {
                this.addIssue('dependencies', file, `Requirements.txt read error: ${error.message}`, 'medium');
            }
        }
    }

    checkPackageDependencies(file, packageJson) {
        const deps = packageJson.dependencies || {};
        const devDeps = packageJson.devDependencies || {};
        
        // Check for missing critical dependencies
        if (packageJson.scripts && packageJson.scripts.start) {
            if (!deps.express && !devDeps.express) {
                this.addIssue('dependencies', file, 'Missing express dependency', 'high');
            }
        }

        // Check for version conflicts
        Object.entries(deps).forEach(([name, version]) => {
            if (version.includes('npm:') || version.includes('git:')) {
                this.addIssue('dependencies', file, `Using non-standard version for ${name}`, 'medium');
            }
        });
    }

    checkPythonRequirements(file, content) {
        const lines = content.split('\n');
        
        lines.forEach((line, index) => {
            const trimmed = line.trim();
            if (trimmed && !trimmed.startsWith('#')) {
                // Check for unpinned versions
                if (!trimmed.includes('==') && !trimmed.includes('>=') && !trimmed.includes('<=') && 
                    !trimmed.includes('~=') && !trimmed.includes('>') && !trimmed.includes('<')) {
                    this.addIssue('dependencies', file, `Unpinned dependency at line ${index + 1}: ${trimmed}`, 'medium');
                }
                
                // Check for security issues
                if (trimmed.includes('==') && trimmed.split('==')[1].match(/^[0-9]+\.[0-9]+\.[0-9]+$/)) {
                    const version = trimmed.split('==')[1];
                    if (this.isVulnerableVersion(trimmed.split('==')[0], version)) {
                        this.addIssue('security', file, `Vulnerable dependency: ${trimmed}`, 'high');
                    }
                }
            }
        });
    }

    async checkConfigurationIssues() {
        console.log('\n🔍 CHECKING CONFIGURATION ISSUES...');
        
        // Check .env files
        const envFiles = this.getAllFiles(this.rootPath, ['.env']);
        
        for (const file of envFiles) {
            try {
                const content = fs.readFileSync(file, 'utf8');
                this.checkEnvFile(file, content);
            } catch (error) {
                this.addIssue('configuration', file, `Env file read error: ${error.message}`, 'medium');
            }
        }

        // Check config files
        const configFiles = this.getAllFiles(this.rootPath, ['config.js', 'config.ts', 'config.py']);
        
        for (const file of configFiles) {
            try {
                const content = fs.readFileSync(file, 'utf8');
                this.checkConfigFile(file, content);
            } catch (error) {
                this.addIssue('configuration', file, `Config file read error: ${error.message}`, 'medium');
            }
        }
    }

    checkEnvFile(file, content) {
        const lines = content.split('\n');
        
        lines.forEach((line, index) => {
            const trimmed = line.trim();
            
            // Check for missing values
            if (trimmed.includes('=') && trimmed.split('=')[1].trim() === '') {
                this.addIssue('configuration', file, `Empty environment variable at line ${index + 1}`, 'medium');
            }
            
            // Check for hardcoded secrets
            if (trimmed.toLowerCase().includes('secret') || trimmed.toLowerCase().includes('key') || 
                trimmed.toLowerCase().includes('password') || trimmed.toLowerCase().includes('token')) {
                const value = trimmed.split('=')[1];
                if (value && value.length > 10 && !value.includes('${') && !value.includes('example')) {
                    this.addIssue('security', file, `Hardcoded secret at line ${index + 1}`, 'high');
                }
            }
        });
    }

    checkConfigFile(file, content) {
        // Check for common configuration issues
        if (content.includes('localhost') && !content.includes('127.0.0.1')) {
            this.addIssue('configuration', file, 'Using localhost instead of 127.0.0.1', 'low');
        }

        // Check for missing error handling
        if (content.includes('process.env.') && !content.includes('try') && !content.includes('catch')) {
            this.addIssue('configuration', file, 'Environment variable access without error handling', 'medium');
        }
    }

    async checkSecurityIssues() {
        console.log('\n🔍 CHECKING SECURITY ISSUES...');
        
        const files = this.getAllFiles(this.rootPath, ['.js', '.ts', '.jsx', '.tsx', '.py']);
        
        for (const file of files) {
            try {
                const content = fs.readFileSync(file, 'utf8');
                this.checkSecurityVulnerabilities(file, content);
            } catch (error) {
                this.addIssue('security', file, `Security analysis error: ${error.message}`, 'medium');
            }
        }
    }

    checkSecurityVulnerabilities(file, content) {
        // Check for hardcoded secrets
        const secretPatterns = [
            /password\s*=\s*['"]\w+['"]/gi,
            /secret\s*=\s*['"]\w+['"]/gi,
            /api_key\s*=\s*['"]\w+['"]/gi,
            /token\s*=\s*['"]\w+['"]/gi
        ];

        secretPatterns.forEach(pattern => {
            if (pattern.test(content)) {
                this.addIssue('security', file, 'Hardcoded secret detected', 'high');
            }
        });

        // Check for SQL injection vulnerabilities
        if (content.includes('SELECT') && content.includes('+') && content.includes("'")) {
            this.addIssue('security', file, 'Potential SQL injection vulnerability', 'high');
        }

        // Check for eval usage
        if (content.includes('eval(')) {
            this.addIssue('security', file, 'Use of eval() function', 'high');
        }

        // Check for console.log in production
        if (content.includes('console.log') && !file.includes('test')) {
            this.addIssue('security', file, 'Console.log in production code', 'medium');
        }
    }

    async checkPerformanceIssues() {
        console.log('\n🔍 CHECKING PERFORMANCE ISSUES...');
        
        const files = this.getAllFiles(this.rootPath, ['.js', '.ts', '.jsx', '.tsx', '.py']);
        
        for (const file of files) {
            try {
                const content = fs.readFileSync(file, 'utf8');
                this.checkPerformanceProblems(file, content);
            } catch (error) {
                this.addIssue('performance', file, `Performance analysis error: ${error.message}`, 'medium');
            }
        }
    }

    checkPerformanceProblems(file, content) {
        // Check for infinite loops
        if (content.includes('while (true)') || content.includes('for (;;)')) {
            this.addIssue('performance', file, 'Potential infinite loop', 'high');
        }

        // Check for synchronous operations in async context
        if (content.includes('async') && content.includes('fs.readFileSync')) {
            this.addIssue('performance', file, 'Synchronous file operation in async context', 'medium');
        }

        // Check for memory leaks
        if (content.includes('setInterval') && !content.includes('clearInterval')) {
            this.addIssue('performance', file, 'setInterval without clearInterval', 'medium');
        }

        // Check for large object allocations
        if (content.includes('new Array(') && content.includes('1000')) {
            this.addIssue('performance', file, 'Large array allocation', 'medium');
        }
    }

    async checkRuntimeErrors() {
        console.log('\n🔍 CHECKING RUNTIME ERRORS...');
        
        // Check for common runtime error patterns
        const files = this.getAllFiles(this.rootPath, ['.js', '.ts', '.jsx', '.tsx', '.py']);
        
        for (const file of files) {
            try {
                const content = fs.readFileSync(file, 'utf8');
                this.checkRuntimeErrorPatterns(file, content);
            } catch (error) {
                this.addIssue('errors', file, `Runtime error analysis failed: ${error.message}`, 'medium');
            }
        }
    }

    checkRuntimeErrorPatterns(file, content) {
        // Check for null/undefined access
        if (content.includes('.length') && !content.includes('if (') && !content.includes('?.')) {
            this.addIssue('errors', file, 'Potential null/undefined access', 'medium');
        }

        // Check for missing error handling
        if (content.includes('JSON.parse') && !content.includes('try') && !content.includes('catch')) {
            this.addIssue('errors', file, 'JSON.parse without error handling', 'high');
        }

        // Check for division by zero
        if (content.includes('/') && !content.includes('if (') && !content.includes('!== 0')) {
            this.addIssue('errors', file, 'Potential division by zero', 'medium');
        }
    }

    async checkForCommonProblems() {
        console.log('\n🔍 CHECKING COMMON PROBLEMS...');
        
        // Check for duplicate files
        await this.checkDuplicateFiles();
        
        // Check for empty files
        await this.checkEmptyFiles();
        
        // Check for large files
        await this.checkLargeFiles();
        
        // Check for missing files
        await this.checkMissingFiles();
    }

    async checkDuplicateFiles() {
        const files = this.getAllFiles(this.rootPath, ['.js', '.ts', '.jsx', '.tsx', '.py']);
        const fileNames = {};
        
        files.forEach(file => {
            const name = path.basename(file);
            if (fileNames[name]) {
                this.addIssue('warnings', file, `Duplicate file name: ${name}`, 'low');
            }
            fileNames[name] = file;
        });
    }

    async checkEmptyFiles() {
        const files = this.getAllFiles(this.rootPath, ['.js', '.ts', '.jsx', '.tsx', '.py']);
        
        files.forEach(file => {
            try {
                const content = fs.readFileSync(file, 'utf8');
                if (content.trim().length === 0) {
                    this.addIssue('warnings', file, 'Empty file', 'low');
                }
            } catch (error) {
                // Skip files that can't be read
            }
        });
    }

    async checkLargeFiles() {
        const files = this.getAllFiles(this.rootPath, ['.js', '.ts', '.jsx', '.tsx', '.py']);
        
        files.forEach(file => {
            try {
                const stats = fs.statSync(file);
                if (stats.size > 100000) { // 100KB
                    this.addIssue('performance', file, `Large file: ${(stats.size / 1024).toFixed(2)}KB`, 'medium');
                }
            } catch (error) {
                // Skip files that can't be read
            }
        });
    }

    async checkMissingFiles() {
        // Check for common missing files
        const commonFiles = [
            'package.json',
            '.env.example',
            'README.md'
        ];
        
        commonFiles.forEach(fileName => {
            const filePath = path.join(this.rootPath, fileName);
            if (!fs.existsSync(filePath)) {
                this.addIssue('warnings', filePath, `Missing common file: ${fileName}`, 'low');
            }
        });
    }

    addIssue(category, file, description, severity) {
        const issue = {
            category,
            file: path.relative(this.rootPath, file),
            description,
            severity,
            timestamp: new Date().toISOString()
        };
        
        this.issues.push(issue);
        this.categories[category].push(issue);
        
        if (severity === 'high') {
            this.categories.critical.push(issue);
        }
    }

    generateSummary() {
        const total = this.issues.length;
        const critical = this.categories.critical.length;
        const syntax = this.categories.syntax.length;
        const imports = this.categories.imports.length;
        const dependencies = this.categories.dependencies.length;
        const security = this.categories.security.length;
        const performance = this.categories.performance.length;
        const errors = this.categories.errors.length;
        const warnings = this.categories.warnings.length;

        return {
            total,
            critical,
            syntax,
            imports,
            dependencies,
            security,
            performance,
            errors,
            warnings,
            severity: critical > 0 ? 'CRITICAL' : total > 10 ? 'HIGH' : total > 5 ? 'MEDIUM' : 'LOW'
        };
    }

    generateIssueReport() {
        console.log('\n' + '='.repeat(120));
        console.log('🔍 COMPREHENSIVE ISSUE DETECTION REPORT');
        console.log('=' .repeat(120));

        const summary = this.generateSummary();
        
        console.log(`\n📊 ISSUE SUMMARY:`);
        console.log(`   Total Issues: ${summary.total}`);
        console.log(`   Critical Issues: ${summary.critical}`);
        console.log(`   Syntax Issues: ${summary.syntax}`);
        console.log(`   Import Issues: ${summary.imports}`);
        console.log(`   Dependency Issues: ${summary.dependencies}`);
        console.log(`   Security Issues: ${summary.security}`);
        console.log(`   Performance Issues: ${summary.performance}`);
        console.log(`   Runtime Errors: ${summary.errors}`);
        console.log(`   Warnings: ${summary.warnings}`);
        console.log(`   Overall Severity: ${summary.severity}`);

        // Show critical issues first
        if (this.categories.critical.length > 0) {
            console.log('\n🚨 CRITICAL ISSUES:');
            this.categories.critical.forEach((issue, index) => {
                console.log(`   ${index + 1}. [${issue.severity.toUpperCase()}] ${issue.file}`);
                console.log(`      ${issue.description}`);
            });
        }

        // Show issues by category
        Object.entries(this.categories).forEach(([category, issues]) => {
            if (category !== 'critical' && issues.length > 0) {
                console.log(`\n${this.getCategoryIcon(category)} ${category.toUpperCase()} ISSUES (${issues.length}):`);
                issues.slice(0, 10).forEach((issue, index) => {
                    console.log(`   ${index + 1}. [${issue.severity.toUpperCase()}] ${issue.file}`);
                    console.log(`      ${issue.description}`);
                });
                
                if (issues.length > 10) {
                    console.log(`   ... and ${issues.length - 10} more issues`);
                }
            }
        });

        console.log('\n' + '='.repeat(120));
    }

    getCategoryIcon(category) {
        const icons = {
            syntax: '📝',
            imports: '📦',
            dependencies: '🔗',
            configuration: '⚙️',
            security: '🔒',
            performance: '⚡',
            errors: '❌',
            warnings: '⚠️'
        };
        return icons[category] || '📋';
    }

    isVulnerableVersion(packageName, version) {
        // Simplified vulnerability check (in real implementation, use a vulnerability database)
        const vulnerablePackages = {
            'lodash': '4.17.15',
            'express': '4.17.3',
            'request': '2.88.2'
        };
        
        return vulnerablePackages[packageName] === version;
    }

    // Helper method to get all files
    getAllFiles(dirPath, extensions = []) {
        try {
            let files = [];
            const items = fs.readdirSync(dirPath);
            
            for (const item of items) {
                const fullPath = path.join(dirPath, item);
                const stat = fs.statSync(fullPath);
                
                if (stat.isDirectory() && !item.startsWith('.') && item !== 'node_modules' && item !== '__pycache__') {
                    files = files.concat(this.getAllFiles(fullPath, extensions));
                } else if (stat.isFile()) {
                    if (extensions.length === 0 || extensions.includes(path.extname(fullPath))) {
                        files.push(fullPath);
                    }
                }
            }
            
            return files;
        } catch (error) {
            return [];
        }
    }
}

module.exports = ComprehensiveIssueDetector;
