// Main Test Runner - Comprehensive End-to-End Testing
const FileSystemTests = require('./test-filesystem.cjs');
const ConfigTests = require('./test-config.cjs');
const NetworkTests = require('./test-network.cjs');
const CodeQualityTests = require('./test-code-quality.cjs');
const SecurityTests = require('./test-security.cjs');

class ComprehensiveTestRunner {
    constructor() {
        this.testSuites = [
            new FileSystemTests(),
            new ConfigTests(),
            new NetworkTests(),
            new CodeQualityTests(),
            new SecurityTests()
        ];
        this.overallResults = {
            totalTests: 0,
            totalPassed: 0,
            totalFailed: 0,
            suiteResults: {},
            startTime: null,
            endTime: null
        };
    }

    async runAllTests() {
        console.log('🚀 STARTING COMPREHENSIVE END-TO-END TESTING SUITE');
        console.log('=' .repeat(100));
        console.log('📅 Test Date:', new Date().toISOString());
        console.log('🎯 Testing Without Servers (Offline Mode)');
        console.log('=' .repeat(100));
        
        this.overallResults.startTime = new Date();

        for (const suite of this.testSuites) {
            console.log(`\n📋 Running ${suite.constructor.name}...`);
            console.log('-'.repeat(80));
            
            try {
                const results = await suite.runTests();
                this.overallResults.suiteResults[suite.constructor.name] = results;
                this.overallResults.totalTests += results.total;
                this.overallResults.totalPassed += results.passed;
                this.overallResults.totalFailed += results.failed;
            } catch (error) {
                console.log(`💥 Suite ${suite.constructor.name} failed: ${error.message}`);
                this.overallResults.totalFailed++;
            }
        }

        this.overallResults.endTime = new Date();
        this.printFinalReport();
        this.generateRecommendations();
        
        return this.overallResults;
    }

    printFinalReport() {
        const duration = this.overallResults.endTime - this.overallResults.startTime;
        const successRate = this.overallResults.totalTests > 0 ? 
            ((this.overallResults.totalPassed / this.overallResults.totalTests) * 100).toFixed(1) : 0;

        console.log('\n' + '='.repeat(100));
        console.log('📊 FINAL COMPREHENSIVE TEST REPORT');
        console.log('=' .repeat(100));
        console.log(`⏱️  Duration: ${duration}ms`);
        console.log(`📈 Total Tests: ${this.overallResults.totalTests}`);
        console.log(`✅ Passed: ${this.overallResults.totalPassed}`);
        console.log(`❌ Failed: ${this.overallResults.totalFailed}`);
        console.log(`📊 Success Rate: ${successRate}%`);
        
        console.log('\n📋 Suite Breakdown:');
        for (const [suiteName, results] of Object.entries(this.overallResults.suiteResults)) {
            const suiteSuccessRate = results.total > 0 ? 
                ((results.passed / results.total) * 100).toFixed(1) : 0;
            console.log(`   ${suiteName}: ${results.passed}/${results.total} (${suiteSuccessRate}%)`);
        }

        if (this.overallResults.totalFailed > 0) {
            console.log('\n❌ FAILED TESTS BY SUITE:');
            for (const [suiteName, results] of Object.entries(this.overallResults.suiteResults)) {
                const failedTests = results.details.filter(r => r.status === 'FAILED' || r.status === 'ERROR');
                if (failedTests.length > 0) {
                    console.log(`\n   ${suiteName}:`);
                    failedTests.forEach(test => {
                        console.log(`     • ${test.name}: ${test.message}`);
                    });
                }
            }
        }

        console.log('\n' + '='.repeat(100));
    }

    generateRecommendations() {
        console.log('🎯 RECOMMENDATIONS & NEXT STEPS');
        console.log('=' .repeat(100));

        const criticalFailures = [];
        const warnings = [];
        const improvements = [];

        // Analyze failures by category
        for (const [suiteName, results] of Object.entries(this.overallResults.suiteResults)) {
            const failedTests = results.details.filter(r => r.status === 'FAILED' || r.status === 'ERROR');
            
            failedTests.forEach(test => {
                if (suiteName === 'FileSystemTests') {
                    criticalFailures.push(`🔴 CRITICAL: ${test.name} - ${test.message}`);
                } else if (suiteName === 'ConfigTests') {
                    criticalFailures.push(`🔴 CRITICAL: ${test.name} - ${test.message}`);
                } else if (suiteName === 'NetworkTests') {
                    warnings.push(`⚠️ WARNING: ${test.name} - ${test.message}`);
                } else if (suiteName === 'CodeQualityTests') {
                    improvements.push(`💡 IMPROVEMENT: ${test.name} - ${test.message}`);
                } else if (suiteName === 'SecurityTests') {
                    criticalFailures.push(`🔴 SECURITY: ${test.name} - ${test.message}`);
                }
            });
        }

        if (criticalFailures.length > 0) {
            console.log('\n🔴 CRITICAL ISSUES (Must Fix):');
            criticalFailures.forEach(issue => console.log(`   ${issue}`));
        }

        if (warnings.length > 0) {
            console.log('\n⚠️ WARNINGS (Should Address):');
            warnings.forEach(warning => console.log(`   ${warning}`));
        }

        if (improvements.length > 0) {
            console.log('\n💡 IMPROVEMENTS (Nice to Have):');
            improvements.forEach(improvement => console.log(`   ${improvement}`));
        }

        // Overall assessment
        const successRate = this.overallResults.totalTests > 0 ? 
            ((this.overallResults.totalPassed / this.overallResults.totalTests) * 100).toFixed(1) : 0;

        console.log('\n🎯 OVERALL ASSESSMENT:');
        if (successRate >= 90) {
            console.log('🟢 EXCELLENT: System is in excellent condition');
        } else if (successRate >= 75) {
            console.log('🟡 GOOD: System is in good condition with some issues');
        } else if (successRate >= 50) {
            console.log('🟠 FAIR: System has significant issues that need attention');
        } else {
            console.log('🔴 POOR: System has critical issues that must be addressed');
        }

        console.log('\n📋 NEXT STEPS:');
        if (criticalFailures.length > 0) {
            console.log('1. Address all critical failures immediately');
            console.log('2. Run tests again after fixes');
            console.log('3. Verify all services can start properly');
        }
        if (warnings.length > 0) {
            console.log('4. Review and address warnings');
            console.log('5. Optimize network and system configuration');
        }
        if (improvements.length > 0) {
            console.log('6. Implement improvements for better code quality');
            console.log('7. Add missing documentation and tests');
        }
        
        console.log('8. Start servers and run integration tests');
        console.log('9. Test full ML pipeline end-to-end');
        console.log('10. Deploy to staging environment for final validation');

        console.log('\n' + '='.repeat(100));
    }

    async fixCommonIssues() {
        console.log('🔧 ATTEMPTING TO FIX COMMON ISSUES...');
        
        const fixes = [];
        
        try {
            // Fix 1: Create missing directories
            const fs = require('fs');
            const path = require('path');
            
            const requiredDirs = [
                'server/logs',
                'server/uploads',
                'client/dist',
                'server/dist'
            ];
            
            for (const dir of requiredDirs) {
                const fullPath = path.join('E:/SATYA-V-2.0', dir);
                if (!fs.existsSync(fullPath)) {
                    fs.mkdirSync(fullPath, { recursive: true });
                    fixes.push(`Created directory: ${dir}`);
                }
            }
            
            // Fix 2: Create basic .env if missing
            if (!fs.existsSync('E:/SATYA-V-2.0/.env')) {
                const envContent = `# Environment Variables
NODE_ENV=development
PORT=5001
DATABASE_URL=postgresql://localhost:5432/satya
SUPABASE_URL=your_supabase_url
SUPABASE_ANON_KEY=your_supabase_anon_key
PYTHON_SERVICE_URL=http://localhost:8000
PYTHON_SERVICE_API_KEY=python-service-api-key
`;
                fs.writeFileSync('E:/SATYA-V-2.0/.env', envContent);
                fixes.push('Created .env file with basic configuration');
            }
            
            // Fix 3: Create basic logs directory
            const logsDir = path.join('E:/SATYA-V-2.0', 'server/logs');
            if (!fs.existsSync(logsDir)) {
                fs.mkdirSync(logsDir, { recursive: true });
                fixes.push('Created logs directory');
            }
            
            if (fixes.length > 0) {
                console.log('✅ Fixes Applied:');
                fixes.forEach(fix => console.log(`   • ${fix}`));
            } else {
                console.log('ℹ️ No common issues found to fix');
            }
            
        } catch (error) {
            console.log('❌ Error applying fixes:', error.message);
        }
        
        return fixes;
    }
}

// Run the comprehensive test suite
async function runComprehensiveTests() {
    const runner = new ComprehensiveTestRunner();
    
    // First, try to fix common issues
    await runner.fixCommonIssues();
    
    // Then run all tests
    const results = await runner.runAllTests();
    
    // Return results for further processing
    return results;
}

// Export for use in other files
module.exports = ComprehensiveTestRunner;

// Run if called directly
if (require.main === module) {
    runComprehensiveTests().catch(console.error);
}
