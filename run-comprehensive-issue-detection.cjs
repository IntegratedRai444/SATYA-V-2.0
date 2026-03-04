// Comprehensive Issue Detection Runner
const ComprehensiveIssueDetector = require('./comprehensive-issue-detector.cjs');

class IssueDetectionRunner {
    constructor() {
        this.detector = new ComprehensiveIssueDetector();
    }

    async runIssueDetection() {
        console.log('🔍 STARTING COMPREHENSIVE ISSUE DETECTION');
        console.log('=' .repeat(120));
        console.log('📅 Analysis Date:', new Date().toISOString());
        console.log('🎯 Objective: Find all types of issues in the codebase');
        console.log('🔍 Method: Comprehensive analysis of syntax, imports, dependencies, security, performance, and runtime errors');
        console.log('=' .repeat(120));
        
        try {
            const results = await this.detector.performComprehensiveAnalysis();
            this.generateFinalReport(results);
            return results;
        } catch (error) {
            console.error('💥 Issue detection failed:', error.message);
            return { error: error.message };
        }
    }

    generateFinalReport(results) {
        if (!results) return;

        const summary = results.summary;
        const categories = results.categories;

        console.log('\n' + '='.repeat(120));
        console.log('🔍 FINAL COMPREHENSIVE ISSUE DETECTION REPORT');
        console.log('=' .repeat(120));

        // Executive Summary
        console.log(`\n🏆 EXECUTIVE SUMMARY:`);
        console.log(`   Total Issues Found: ${summary.total}`);
        console.log(`   Critical Issues: ${summary.critical}`);
        console.log(`   Overall Severity: ${summary.severity}`);
        
        if (summary.critical > 0) {
            console.log(`   🚨 IMMEDIATE ACTION REQUIRED`);
        } else if (summary.total > 20) {
            console.log(`   ⚠️ HIGH PRIORITY - Many issues found`);
        } else if (summary.total > 10) {
            console.log(`   🟡 MEDIUM PRIORITY - Moderate issues found`);
        } else {
            console.log(`   ✅ LOW PRIORITY - Few issues found`);
        }

        // Issue Breakdown
        console.log('\n📊 ISSUE BREAKDOWN:');
        console.log(`   🚨 Critical Issues: ${summary.critical}`);
        console.log(`   📝 Syntax Issues: ${summary.syntax}`);
        console.log(`   📦 Import Issues: ${summary.imports}`);
        console.log(`   🔗 Dependency Issues: ${summary.dependencies}`);
        console.log(`   🔒 Security Issues: ${summary.security}`);
        console.log(`   ⚡ Performance Issues: ${summary.performance}`);
        console.log(`   ❌ Runtime Errors: ${summary.errors}`);
        console.log(`   ⚠️ Warnings: ${summary.warnings}`);

        // Priority Actions
        console.log('\n🎯 PRIORITY ACTIONS:');
        
        if (summary.critical > 0) {
            console.log('🚨 CRITICAL - Fix these immediately:');
            categories.critical.forEach((issue, index) => {
                console.log(`   ${index + 1}. ${issue.file}: ${issue.description}`);
            });
        }

        if (summary.security > 0) {
            console.log('\n🔒 SECURITY - Address these security issues:');
            categories.security.slice(0, 5).forEach((issue, index) => {
                console.log(`   ${index + 1}. ${issue.file}: ${issue.description}`);
            });
        }

        if (summary.syntax > 0) {
            console.log('\n📝 SYNTAX - Fix these syntax issues:');
            categories.syntax.slice(0, 5).forEach((issue, index) => {
                console.log(`   ${index + 1}. ${issue.file}: ${issue.description}`);
            });
        }

        if (summary.imports > 0) {
            console.log('\n📦 IMPORTS - Fix these import issues:');
            categories.imports.slice(0, 5).forEach((issue, index) => {
                console.log(`   ${index + 1}. ${issue.file}: ${issue.description}`);
            });
        }

        if (summary.dependencies > 0) {
            console.log('\n🔗 DEPENDENCIES - Fix these dependency issues:');
            categories.dependencies.slice(0, 5).forEach((issue, index) => {
                console.log(`   ${index + 1}. ${issue.file}: ${issue.description}`);
            });
        }

        if (summary.performance > 0) {
            console.log('\n⚡ PERFORMANCE - Optimize these performance issues:');
            categories.performance.slice(0, 5).forEach((issue, index) => {
                console.log(`   ${index + 1}. ${issue.file}: ${issue.description}`);
            });
        }

        if (summary.errors > 0) {
            console.log('\n❌ RUNTIME ERRORS - Fix these potential runtime errors:');
            categories.errors.slice(0, 5).forEach((issue, index) => {
                console.log(`   ${index + 1}. ${issue.file}: ${issue.description}`);
            });
        }

        // Recommendations
        console.log('\n🎯 RECOMMENDATIONS:');
        
        if (summary.critical > 0) {
            console.log('1. 🚨 Fix all critical issues immediately');
            console.log('2. 🔒 Address security vulnerabilities');
            console.log('3. 📝 Fix syntax errors that prevent compilation');
        } else if (summary.total > 20) {
            console.log('1. 📊 Focus on high-priority issues first');
            console.log('2. 🔒 Review and fix security issues');
            console.log('3. ⚡ Optimize performance bottlenecks');
        } else {
            console.log('1. ✅ Codebase is in good condition');
            console.log('2. 🔍 Address remaining minor issues');
            console.log('3. 📈 Continue monitoring for new issues');
        }

        // Next Steps
        console.log('\n📋 NEXT STEPS:');
        console.log('1. Review detailed issue list above');
        console.log('2. Prioritize critical and security issues');
        console.log('3. Fix issues in order of severity');
        console.log('4. Test fixes thoroughly');
        console.log('5. Monitor for regressions');

        console.log('\n' + '='.repeat(120));
    }
}

// Run analysis if called directly
if (require.main === module) {
    const runner = new IssueDetectionRunner();
    runner.runIssueDetection().catch(console.error);
}

module.exports = IssueDetectionRunner;
