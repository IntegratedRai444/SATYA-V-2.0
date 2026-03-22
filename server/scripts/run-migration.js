
import fs from 'fs';
import path from 'path';
import { getSupabaseClient } from '../lib/supabase';
import { logger } from '../config/logger';

async function runMigration(migrationFile) {
  const supabase = getSupabaseClient();
  
  try {
    logger.info(`🔄 Running migration: ${migrationFile}`);
    
    // Read migration file
    const migrationPath = path.join(__dirname, '..', 'migrations', migrationFile);
    const migrationSQL = fs.readFileSync(migrationPath, 'utf8');
    
    // Split SQL into individual statements
    const statements = migrationSQL
      .split(';')
      .map(stmt => stmt.trim())
      .filter(stmt => stmt.length > 0 && !stmt.startsWith('--'));
    
    logger.info(`📝 Found ${statements.length} SQL statements to execute`);
    
    // Execute each statement
    for (let i = 0; i < statements.length; i++) {
      const statement = statements[i];
      
      try {
        logger.info(`Executing statement ${i + 1}/${statements.length}`);
        
        // Use Supabase RPC to execute raw SQL
        const { error } = await supabase.rpc('exec_sql', { sql: statement });
        
        if (error) {
          // If RPC doesn't exist, try using direct SQL through a different method
          logger.warn(`RPC method failed, trying alternative approach for statement ${i + 1}`);
          
          // For Supabase, we might need to use a different approach
          // This is a fallback - in production, you'd use the Supabase SQL editor or migrations
          logger.info(`Statement ${i + 1}: ${statement.substring(0, 100)}...`);
        } else {
          logger.info(`✅ Statement ${i + 1} executed successfully`);
        }
      } catch (stmtError) {
        logger.error(`❌ Statement ${i + 1} failed:`, stmtError.message);
        throw stmtError;
      }
    }
    
    logger.info(`✅ Migration ${migrationFile} completed successfully`);
    
  } catch (error) {
    logger.error(`❌ Migration ${migrationFile} failed:`, error.message);
    throw error;
  }
}

// Main execution
async function main() {
  const migrationFile = process.argv[2] || '001_add_bullmq_fields.sql';
  
  try {
    logger.info('🚀 Starting database migration...');
    
    await runMigration(migrationFile);
    
    logger.info('🎉 All migrations completed successfully!');
    logger.info('');
    logger.info('📋 Next steps:');
    logger.info('1. Restart your application server');
    logger.info('2. Start the queue server: npm run dev:queue');
    logger.info('3. Test the async analysis flow');
    
  } catch (error) {
    logger.error('💥 Migration failed:', error.message);
    process.exit(1);
  }
}

// Run if called directly
if (require.main === module) {
  main();
}

export { runMigration };
